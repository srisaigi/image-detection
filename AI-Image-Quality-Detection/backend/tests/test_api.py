from fastapi.testclient import TestClient
from app.main import app
from app.database import init_db
import io
from PIL import Image

client = TestClient(app)

# ensure DB tables exist for tests
init_db()

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json().get('status') == 'healthy'

def test_analyze_empty():
    # send invalid file
    r = client.post('/api/analyze')
    assert r.status_code == 422

def test_analyze_file():
    # create a small image
    img = Image.new('RGB', (64,64), color=(128,128,128))
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    files = {'file': ('test.jpg', buf, 'image/jpeg')}
    r = client.post('/api/analyze', files=files)
    assert r.status_code == 200
    data = r.json()
    assert 'quality_score' in data
