"""Pull bootstrap-static, fixtures and every player's element-summary into analysis/cache/.

Run: .venv\\Scripts\\python analysis\\pull_data.py   (about 5 minutes on a cold cache)
"""
import sys

from fpl_cache import get


def main():
    boot = get("bootstrap-static/", max_age_hours=6)
    get("fixtures/", max_age_hours=6)
    ids = [p["id"] for p in boot["elements"]]
    for i, pid in enumerate(ids, 1):
        get(f"element-summary/{pid}/", max_age_hours=24)
        if i % 100 == 0:
            print(f"{i}/{len(ids)} element-summaries", flush=True)
    print(f"done: {len(ids)} players", flush=True)


if __name__ == "__main__":
    sys.exit(main())
