import hashlib  # Import hashlib to generate SHA-256 hashes for deterministic cache keys
import json  # Import json to serialize and deserialize search results for cache storage
import logging  # Import logging to record cache hits, misses, and connection warnings
import time  # Import time to track monotonic timestamps for in-memory cache expiration
from abc import ABC, abstractmethod  # Import ABC and abstractmethod to define an abstract base provider class
from dataclasses import asdict, dataclass  # Import dataclass decorator and asdict helper to convert objects to dicts
from datetime import datetime, timezone  # Import datetime and timezone to parse and normalize publication timestamps

import httpx  # Import httpx to make asynchronous HTTP POST requests to search APIs

logger = logging.getLogger("framinglens.search")  # Create a named logger instance for this search module

# Default cache expiry: 6 hours (same query repeat hone par API quota bachega)
DEFAULT_CACHE_TTL_SECONDS = 6 * 3600  # Set default cache Time-To-Live to 21,600 seconds (6 hours)


# Ek single web search result ka standard format
@dataclass  # Decorator that automatically generates __init__, __repr__, etc. for SearchHit
class SearchHit:  # Define a standardized data container for a single search result
    url: str  # The target URL of the search result
    title: str  # The title/headline of the web page
    snippet: str  # A brief text excerpt or summary of the page content
    published_at: datetime | None = None  # Optional publication timestamp (defaults to None)
    source_domain: str | None = None  # Optional domain name of the source (defaults to None)


# SearchProvider.search() ka return object (cached flag ke saath)
@dataclass  # Decorator to auto-generate boilerplate methods for SearchResponse
class SearchResponse:  # Define the wrapper object returned by any search provider
    query: str  # The cleaned search query string that was executed
    provider: str  # The name of the search provider used (e.g., "tavily")
    hits: list[SearchHit]  # The list of standardized SearchHit results returned
    cached: bool = False  # Boolean flag indicating whether results came from cache (True) or live API (False)


class SearchCache:  # Define a two-tier cache (Redis + local memory fallback) for search results
    """Har search query aur uske results ko Redis (ya fallback memory) mein cache karta hai."""  # Docstring explaining cache purpose

    def __init__(self, redis_url: str | None = None, ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS):  # Initialize cache with optional Redis URL and TTL
        self.ttl = ttl_seconds  # Store the cache expiration duration in seconds
        self._memory: dict[str, tuple[float, str]] = {}  # Initialize an in-memory fallback dict mapping keys to (expiry_time, json_payload)
        self._redis = None  # Initialize the async Redis client reference as None
        if redis_url:  # Check if a Redis connection URL was provided
            try:  # Attempt to initialize the Redis client safely
                import redis.asyncio as aioredis  # Dynamically import async Redis library only when needed
                self._redis = aioredis.from_url(redis_url, decode_responses=True)  # Create an async Redis client that decodes bytes to UTF-8 strings
            except Exception as exc:  # Catch any import or connection initialization errors
                logger.warning("redis_cache_unavailable_falling_back_to_memory", extra={"error": str(exc)})  # Log a warning and continue using memory cache

    def _make_key(self, provider: str, query: str, max_results: int) -> str:  # Helper method to build a unique, fixed-length cache key
        # Query ko normalize karke SHA-256 cache key banao
        norm = f"{provider}:{query.strip().lower()}:{max_results}"  # Normalize provider, lowercase trimmed query, and result limit into one string
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()  # Compute the hexadecimal SHA-256 hash of the normalized string
        return f"framinglens:search:{digest}"  # Return the namespaced cache key string

    async def get(self, provider: str, query: str, max_results: int) -> list[SearchHit] | None:  # Retrieve cached SearchHit items if available and unexpired
        key = self._make_key(provider, query, max_results)  # Generate the cache key for the given lookup parameters
        raw: str | None = None  # Initialize variable to hold the raw JSON string from cache

        # Pehle Redis check karo
        if self._redis is not None:  # Check if the Redis client is configured
            try:  # Attempt to fetch the value from Redis
                raw = await self._redis.get(key)  # Asynchronously query Redis for the key
            except Exception:  # Ignore Redis runtime errors so execution can fall back to memory
                raw = None  # Ensure raw remains None if Redis lookup fails

        # Agar Redis mein nahi mila toh local memory cache check karo
        if raw is None and key in self._memory:  # If not found in Redis, check if the key exists in local memory
            expires_at, payload = self._memory[key]  # Unpack the expiration timestamp and stored JSON string
            if time.monotonic() < expires_at:  # Verify that the cached entry has not expired yet
                raw = payload  # Use the valid in-memory JSON payload
            else:  # If the entry has expired
                del self._memory[key]  # Remove the stale entry from memory to free space

        if not raw:  # If neither Redis nor memory returned valid cached data
            return None  # Return None to signal a cache miss

        items = json.loads(raw)  # Parse the JSON string back into a list of dictionaries
        hits: list[SearchHit] = []  # Initialize an empty list to reconstruct SearchHit objects
        for item in items:  # Iterate over each serialized result dictionary
            pub_dt = datetime.fromisoformat(item["published_at"]) if item.get("published_at") else None  # Convert ISO date string back to datetime if present
            hits.append(  # Reconstruct and append a SearchHit instance to the list
                SearchHit(  # Instantiate SearchHit with fields from the dictionary
                    url=item["url"],  # Assign the cached URL
                    title=item["title"],  # Assign the cached title
                    snippet=item["snippet"],  # Assign the cached text snippet
                    published_at=pub_dt,  # Assign the parsed datetime (or None)
                    source_domain=item.get("source_domain"),  # Assign the optional source domain
                )
            )
        return hits  # Return the reconstructed list of SearchHit objects

    async def set(self, provider: str, query: str, max_results: int, hits: list[SearchHit]) -> None:  # Store search results in both memory and Redis caches
        key = self._make_key(provider, query, max_results)  # Generate the cache key for this query
        serialized_items = []  # Initialize a list to hold JSON-serializable dictionaries
        for h in hits:  # Loop through each SearchHit object to serialize it
            d = asdict(h)  # Convert the SearchHit dataclass instance into a standard Python dict
            d["published_at"] = h.published_at.isoformat() if h.published_at else None  # Convert datetime to ISO-8601 string so json.dumps can serialize it
            serialized_items.append(d)  # Add the serialized dict to the list
        raw = json.dumps(serialized_items)  # Encode the list of dicts into a single JSON string

        # Memory aur Redis dono mein save karo
        self._memory[key] = (time.monotonic() + self.ttl, raw)  # Save the JSON string in local memory along with its future expiration timestamp
        if self._redis is not None:  # Check if Redis client is available
            try:  # Attempt to write to Redis
                await self._redis.setex(key, self.ttl, raw)  # Store the JSON string in Redis with automatic TTL expiration
            except Exception:  # Silently ignore Redis write failures since local memory cache already succeeded
                pass  # No-op on Redis error


class SearchProvider(ABC):  # Define an abstract base class that all concrete search providers must inherit from
    """Abstract interface: kal Brave, Tavily, ya Serper swap karna ho toh sirf isi ko implement karna hai."""  # Docstring explaining extensibility

    provider_name: str = "base"  # Default provider identifier string (overridden by subclasses)

    def __init__(self, cache: SearchCache | None = None):  # Initialize provider with an optional shared SearchCache
        self.cache = cache or SearchCache()  # Use the provided SearchCache or instantiate a default one

    @abstractmethod  # Decorator enforcing that subclasses must implement this method
    async def _execute_search(self, query: str, max_results: int) -> list[SearchHit]:  # Abstract method signature for performing the actual API call
        """Asli API call subclass implement karega."""  # Docstring noting subclasses handle provider-specific HTTP calls

    async def search(self, query: str, max_results: int = 10) -> SearchResponse:  # Public search method implementing cache-aside logic
        clean_query = query.strip()  # Remove leading and trailing whitespace from the user's query
        if not clean_query:  # Check if the cleaned query is empty
            return SearchResponse(query=clean_query, provider=self.provider_name, hits=[], cached=False)  # Return an empty response immediately without hitting cache or API

        # 1. Cache hit check: repeat query par API call bilkul nahi hogi
        cached_hits = await self.cache.get(self.provider_name, clean_query, max_results)  # Check the cache for existing results matching this query
        if cached_hits is not None:  # If valid cached results were found
            logger.info("search_cache_hit", extra={"provider": self.provider_name, "query": clean_query})  # Log a structured cache hit event
            return SearchResponse(  # Return a SearchResponse populated from cache
                query=clean_query,  # Include the cleaned query
                provider=self.provider_name,  # Include the provider name
                hits=cached_hits,  # Include the cached SearchHit list
                cached=True,  # Mark response as served from cache
            )

        # 2. Cache miss: live search API call karo aur result cache mein store karo
        hits = await self._execute_search(clean_query, max_results)  # Execute the live search via the subclass implementation
        await self.cache.set(self.provider_name, clean_query, max_results, hits)  # Store the freshly fetched results in the cache for future reuse
        logger.info(  # Log a structured cache miss event along with result count
            "search_cache_miss_stored",  # Log message identifier
            extra={"provider": self.provider_name, "query": clean_query, "count": len(hits)},  # Structured metadata for observability
        )
        return SearchResponse(  # Return a SearchResponse populated from the live API
            query=clean_query,  # Include the cleaned query
            provider=self.provider_name,  # Include the provider name
            hits=hits,  # Include the newly fetched SearchHit list
            cached=False,  # Mark response as freshly fetched (not cached)
        )


class TavilySearchProvider(SearchProvider):  # Concrete implementation of SearchProvider using the Tavily Search API
    """Tavily News/Web Search API integration (free tier: 1,000 credits/month, topic='news')."""  # Docstring describing Tavily provider details

    provider_name = "tavily"  # Override provider_name to identify Tavily in logs and cache keys
    ENDPOINT = "https://api.tavily.com/search"  # Define the Tavily REST API search endpoint URL

    def __init__(self, api_key: str, cache: SearchCache | None = None, timeout_seconds: float = 15.0):  # Initialize Tavily provider with API key, cache, and timeout
        super().__init__(cache=cache)  # Call parent SearchProvider.__init__ to set up self.cache
        if not api_key:  # Validate that a non-empty API key was supplied
            raise ValueError("TAVILY_API_KEY is required for TavilySearchProvider")  # Raise an error immediately if API key is missing
        self.api_key = api_key  # Store the Tavily API key on the instance
        self.timeout = httpx.Timeout(timeout_seconds, connect=5.0)  # Configure HTTP timeout (5s to establish connection, 15s total read/write)

    async def _execute_search(self, query: str, max_results: int) -> list[SearchHit]:  # Implement the actual async HTTP call to Tavily
        payload = {  # Build the JSON request body expected by Tavily's API
            "api_key": self.api_key,  # Pass authentication API key in the payload
            "query": query,  # Pass the search query string
            "topic": "news",  # Restrict search scope to news articles
            "search_depth": "basic",  # Use basic search depth (costs 1 API credit per request)
            "max_results": max_results,  # Limit the number of returned results
            "include_answer": False,  # Disable AI-generated summary answer to save overhead
            "include_raw_content": False,  # Exclude full raw HTML/text content to keep response lightweight
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:  # Open an async HTTP client session with the configured timeout
            resp = await client.post(self.ENDPOINT, json=payload)  # Send an async HTTP POST request with the JSON payload
            resp.raise_for_status()  # Raise an httpx.HTTPStatusError if the response status is 4xx or 5xx
            data = resp.json()  # Parse the JSON response body into a Python dictionary

        hits: list[SearchHit] = []  # Initialize an empty list to store parsed SearchHit items
        for item in data.get("results", []):  # Iterate safely over the "results" list in Tavily's response
            raw_date = item.get("published_date")  # Extract the optional published_date string
            pub_dt = None  # Default parsed publication datetime to None
            if raw_date:  # If a publication date string is present
                try:  # Attempt to parse the ISO-formatted date string
                    pub_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))  # Replace trailing 'Z' with UTC offset and parse into datetime
                    if pub_dt.tzinfo is None:  # Check if the parsed datetime lacks timezone info (naive)
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)  # Explicitly attach UTC timezone to make it timezone-aware
                except ValueError:  # Catch malformed date strings that fail ISO parsing
                    pub_dt = None  # Fall back to None instead of crashing the whole search

            hits.append(  # Create a standardized SearchHit and append it to hits
                SearchHit(  # Instantiate SearchHit from Tavily's result fields
                    url=item.get("url", "").strip(),  # Extract and trim the result URL (defaulting to empty string)
                    title=(item.get("title") or "").strip(),  # Extract and trim the title (handling None safely)
                    snippet=(item.get("content") or "").strip(),  # Map Tavily's "content" field to snippet and trim whitespace
                    published_at=pub_dt,  # Attach the parsed UTC datetime (or None)
                )
            )
        return [h for h in hits if h.url]  # Filter out any results missing a valid URL and return the clean list