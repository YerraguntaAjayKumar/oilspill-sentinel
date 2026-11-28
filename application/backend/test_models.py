import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

import asyncio
from app.database.repositories.model_repository import model_repo

async def run():
    print("1. Starting list_all...")
    res = await model_repo.list_all()
    print("2. Initial count:", len(res))
    json_path = backend_dir / "app" / "model_registry" / "initial_models.json"
    print("3. Seeding from:", json_path)
    count = await model_repo.seed_from_file(json_path)
    print("4. Seeded:", count)
    models = await model_repo.list_all()
    print("5. Models count:", len(models))
    for m in models:
        print(f"   * {m.name} | Active: {m.is_active} | Version: {m.version}")

if __name__ == "__main__":
    asyncio.run(run())
