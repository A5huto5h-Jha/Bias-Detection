import uuid
from fastapi.testclient import TestClient
from backend.main import app
from backend.database.session import SessionLocal
from backend.database.models import Publisher

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app_name"] == "FramingLens"


def test_investigation_stub_lifecycle():
    create_resp = client.post(
        "/investigations",
        json={"input_type": "url", "submitted_url": "https://example.com/news"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["status"] == "queued"

    get_resp = client.get(f"/investigations/{created['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == created["id"]


def test_database_create_and_read():
    db = SessionLocal()
    domain = f"test-{uuid.uuid4().hex[:8]}.example.com"
    try:
        pub = Publisher(name="Test Outlet", domain=domain, region="Global", outlet_type="wire")
        db.add(pub)
        db.commit()
        db.refresh(pub)

        fetched = db.query(Publisher).filter_by(domain=domain).first()
        assert fetched is not None
        assert fetched.name == "Test Outlet"

        db.delete(fetched)
        db.commit()
    finally:
        db.close()