"""
Bluesky List Updater

Maintains two curated lists on your Bluesky profile:
  1. Taste Matches — accounts that like the same things as you
  2. Mutual Closeness — accounts where the match goes both ways

Designed to run hourly via cron.
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone

from atproto import Client

from bsky_core import (
    login,
    make_async_clients,
    fetch_my_likes,
    compute_scores,
    compute_mutual_scores,
    compute_mutual_ranked,
    fetch_profiles_async,
)

# ============================================================
# CONFIGURATION
# ============================================================

HANDLE = ""
APP_PASSWORD = ""

SEED_LIKES = 500
MAX_LIKERS_PER_POST = 500
TOP_N = 20
CANDIDATE_LIKES_TO_FETCH = 500
CONCURRENCY = 20

TASTE_LIST_NAME = "Taste Matches"
TASTE_LIST_DESC = "Accounts that like the same things as me (auto-updated hourly)"
MUTUAL_LIST_NAME = "Mutual Closeness"
MUTUAL_LIST_DESC = "Accounts where the taste match goes both ways (auto-updated hourly)"

# ============================================================
# END CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "state.json")


def now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# List management
# ---------------------------------------------------------------------------

def create_list(auth_client, my_did, name, description):
    """Create a curate list and return its AT-URI."""
    resp = auth_client.com.atproto.repo.create_record(
        data={
            "repo": my_did,
            "collection": "app.bsky.graph.list",
            "record": {
                "$type": "app.bsky.graph.list",
                "purpose": "app.bsky.graph.defs#curatelist",
                "name": name,
                "description": description,
                "createdAt": now_iso(),
            },
        }
    )
    print(f"  Created list '{name}': {resp.uri}")
    return resp.uri


def get_list_members(auth_client, my_did, list_uri):
    """Get all listitem record URIs belonging to a specific list."""
    cursor = None
    members = []  # [(record_uri, subject_did)]
    while True:
        resp = auth_client.com.atproto.repo.list_records(
            params={
                "repo": my_did,
                "collection": "app.bsky.graph.listitem",
                "limit": 100,
                "cursor": cursor,
            }
        )
        if not resp.records:
            break
        for rec in resp.records:
            if rec.value.list == list_uri:
                members.append((rec.uri, rec.value.subject))
        if not resp.cursor:
            break
        cursor = resp.cursor
    return members


def clear_list(auth_client, my_did, list_uri):
    """Remove all members from a list."""
    members = get_list_members(auth_client, my_did, list_uri)
    if not members:
        print("  List already empty.")
        return

    print(f"  Removing {len(members)} existing members...")
    for record_uri, _ in members:
        rkey = record_uri.split("/")[-1]
        auth_client.com.atproto.repo.delete_record(
            data={
                "repo": my_did,
                "collection": "app.bsky.graph.listitem",
                "rkey": rkey,
            }
        )


def add_to_list(auth_client, my_did, list_uri, dids):
    """Add a list of DIDs to a Bluesky list."""
    print(f"  Adding {len(dids)} members...")
    for did in dids:
        auth_client.com.atproto.repo.create_record(
            data={
                "repo": my_did,
                "collection": "app.bsky.graph.listitem",
                "record": {
                    "$type": "app.bsky.graph.listitem",
                    "subject": did,
                    "list": list_uri,
                    "createdAt": now_iso(),
                },
            }
        )


def ensure_list(auth_client, my_did, state, state_key, name, description):
    """Load list URI from state, or create the list if it doesn't exist."""
    list_uri = state.get(state_key)

    if list_uri:
        # Verify the list still exists
        try:
            rkey = list_uri.split("/")[-1]
            auth_client.com.atproto.repo.get_record(
                params={
                    "repo": my_did,
                    "collection": "app.bsky.graph.list",
                    "rkey": rkey,
                }
            )
            return list_uri
        except Exception:
            print(f"  List '{name}' was deleted, recreating...")

    list_uri = create_list(auth_client, my_did, name, description)
    state[state_key] = list_uri
    save_state(state)
    return list_uri


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def async_main():
    print(f"\n[{now_iso()}] Bluesky List Updater starting...")

    # Login
    auth_client, my_did = login(HANDLE, APP_PASSWORD)

    # Ensure lists exist
    state = load_state()
    taste_uri = ensure_list(
        auth_client, my_did, state, "taste_list_uri",
        TASTE_LIST_NAME, TASTE_LIST_DESC,
    )
    mutual_uri = ensure_list(
        auth_client, my_did, state, "mutual_list_uri",
        MUTUAL_LIST_NAME, MUTUAL_LIST_DESC,
    )

    # Fetch likes
    print(f"\n  Fetching last {SEED_LIKES} likes...")
    my_likes = fetch_my_likes(auth_client, SEED_LIKES)
    print(f"  Got {len(my_likes)} liked posts.")

    if not my_likes:
        print("  No likes found, skipping.")
        return

    my_liked_uris = {item.post.uri for item in my_likes}

    # Score
    public_client, pds_client, sem = make_async_clients(CONCURRENCY)

    print(f"\n  Building co-rater graph...")
    start = time.time()
    scores, _ = await compute_scores(
        my_did, my_likes, public_client, sem,
        max_likers_per_post=MAX_LIKERS_PER_POST,
    )
    print(f"  Found {len(scores)} co-raters in {time.time() - start:.0f}s.")

    # Rank
    ranked = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)[:TOP_N]

    # Mutual scoring
    print(f"\n  Computing mutual closeness for top {TOP_N}...")
    start = time.time()
    mutual_data = await compute_mutual_scores(
        my_liked_uris, ranked, pds_client, sem,
        candidate_likes_to_fetch=CANDIDATE_LIKES_TO_FETCH,
    )
    print(f"  Mutual scoring done in {time.time() - start:.0f}s.")

    mutual_ranked = compute_mutual_ranked(ranked, mutual_data)

    # Update taste matches list
    taste_dids = [did for did, _ in ranked]
    print(f"\n  Updating '{TASTE_LIST_NAME}' list...")
    clear_list(auth_client, my_did, taste_uri)
    add_to_list(auth_client, my_did, taste_uri, taste_dids)

    # Update mutual closeness list (only those with nonzero mutual score)
    mutual_dids = [did for did, mscore, _, _ in mutual_ranked if mscore > 0]
    if not mutual_dids:
        # Fall back to top N by mutual score even if zero
        mutual_dids = [did for did, _, _, _ in mutual_ranked[:TOP_N]]
    print(f"\n  Updating '{MUTUAL_LIST_NAME}' list ({len(mutual_dids)} accounts)...")
    clear_list(auth_client, my_did, mutual_uri)
    add_to_list(auth_client, my_did, mutual_uri, mutual_dids)

    # Log summary
    public_client_profiles, _, _ = make_async_clients(CONCURRENCY)
    all_dids = list(set(taste_dids + mutual_dids))
    profiles = await fetch_profiles_async(public_client, sem, all_dids)

    print(f"\n  Taste Matches list:")
    for i, did in enumerate(taste_dids[:10], 1):
        p = profiles.get(did)
        handle = p.handle if p else did[:30]
        print(f"    {i}. @{handle}")
    if len(taste_dids) > 10:
        print(f"    ... and {len(taste_dids) - 10} more")

    print(f"\n  Mutual Closeness list:")
    for i, did in enumerate(mutual_dids[:10], 1):
        p = profiles.get(did)
        handle = p.handle if p else did[:30]
        print(f"    {i}. @{handle}")
    if len(mutual_dids) > 10:
        print(f"    ... and {len(mutual_dids) - 10} more")

    print(f"\n  Done!")


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
