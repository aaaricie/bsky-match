"""
Shared scoring and API logic for Bluesky taste matching.

Used by bsky_lists.py and bsky_clusters.py.
"""

import asyncio
import math
from collections import defaultdict
from atproto import Client, AsyncClient


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def login(handle, app_password):
    """Login and return (auth_client, my_did)."""
    auth_client = Client()
    auth_client.login(login=handle, password=app_password)
    print(f"  Logged in as {auth_client.me.handle} ({auth_client.me.did})")
    return auth_client, auth_client.me.did


def make_async_clients(concurrency=20):
    """Create async clients + semaphore for parallel API work."""
    public_client = AsyncClient(base_url="https://public.api.bsky.app")
    pds_client = AsyncClient(base_url="https://bsky.social")
    sem = asyncio.Semaphore(concurrency)
    return public_client, pds_client, sem


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_my_likes(auth_client, limit):
    """Fetch the user's recent liked posts (authenticated, sync)."""
    cursor = None
    likes = []
    while len(likes) < limit:
        batch = min(100, limit - len(likes))
        resp = auth_client.app.bsky.feed.get_actor_likes(
            params={"actor": auth_client.me.did, "limit": batch, "cursor": cursor}
        )
        if not resp.feed:
            break
        likes.extend(resp.feed)
        print(f"\r  Fetched {len(likes)} of your likes...", end="", flush=True)
        if not resp.cursor:
            break
        cursor = resp.cursor
    print()
    return likes


async def fetch_post_likers(client, sem, post_uri, max_likers):
    """Fetch DIDs of users who liked a post (async, unauthenticated)."""
    cursor = None
    likers = []
    while len(likers) < max_likers:
        batch = min(100, max_likers - len(likers))
        async with sem:
            try:
                resp = await client.app.bsky.feed.get_likes(
                    params={"uri": post_uri, "limit": batch, "cursor": cursor}
                )
            except Exception:
                break
        if not resp.likes:
            break
        for like in resp.likes:
            likers.append(like.actor.did)
        if not resp.cursor:
            break
        cursor = resp.cursor
    return likers


async def fetch_user_likes(client, sem, did, limit):
    """Fetch a user's recent liked post URIs via listRecords on PDS (async)."""
    cursor = None
    liked_uris = set()
    while len(liked_uris) < limit:
        batch = min(100, limit - len(liked_uris))
        async with sem:
            try:
                resp = await client.com.atproto.repo.list_records(
                    params={
                        "repo": did,
                        "collection": "app.bsky.feed.like",
                        "limit": batch,
                        "cursor": cursor,
                    }
                )
            except Exception:
                break
        if not resp.records:
            break
        for rec in resp.records:
            liked_uris.add(rec.value.subject.uri)
        if not resp.cursor:
            break
        cursor = resp.cursor
    return liked_uris


async def fetch_profiles_async(client, sem, dids):
    """Batch-fetch profiles (async, unauthenticated)."""
    profiles = {}

    async def fetch_chunk(chunk):
        async with sem:
            try:
                resp = await client.app.bsky.actor.get_profiles(
                    params={"actors": chunk}
                )
                for p in resp.profiles:
                    profiles[p.did] = p
            except Exception:
                pass

    tasks = []
    for i in range(0, len(dids), 25):
        tasks.append(fetch_chunk(dids[i : i + 25]))
    await asyncio.gather(*tasks)
    return profiles


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

async def compute_scores(my_did, my_likes, public_client, sem,
                         max_likers_per_post=500):
    """
    Build co-rater graph and score each candidate.

    Returns (scores, co_rater_paths) where:
      scores = {did: {"score": float, "co_likes": int}}
      co_rater_paths = {did: {post_uri: weight}}  (needed for clustering)
    """
    co_rater_paths = defaultdict(lambda: defaultdict(float))
    post_popularity = {}
    completed = 0
    total = len(my_likes)

    async def process_post(item):
        nonlocal completed
        post_uri = item.post.uri
        popularity = item.post.like_count or 1
        author_did = item.post.author.did

        likers = await fetch_post_likers(
            public_client, sem, post_uri, max_likers_per_post
        )

        completed += 1
        print(
            f"\r  Scanning co-likers: {completed}/{total} "
            f"(last post had {popularity} likes, {len(likers)} fetched)",
            end="",
            flush=True,
        )

        return post_uri, popularity, author_did, likers

    results = await asyncio.gather(*[process_post(item) for item in my_likes])
    print()

    for post_uri, popularity, author_did, likers in results:
        post_popularity[post_uri] = popularity

        liker_set = set(likers)
        if author_did != my_did and author_did not in liker_set:
            likers.append(author_did)

        n_likers = max(len(likers), 1)

        for liker_did in likers:
            if liker_did == my_did:
                continue
            weight = 1.0 / n_likers
            co_rater_paths[liker_did][post_uri] += weight

    scores = {}
    for did, post_weights in co_rater_paths.items():
        num_paths = len(post_weights)
        base_score = sum(post_weights.values())
        boosted = base_score * (num_paths ** 0.3)
        avg_pop = sum(
            post_popularity.get(uri, 1) for uri in post_weights
        ) / max(num_paths, 1)
        final_score = boosted / (avg_pop ** 0.2)

        scores[did] = {
            "score": final_score,
            "co_likes": num_paths,
        }

    return scores, dict(co_rater_paths)


async def compute_mutual_scores(my_liked_uris, candidates, pds_client, sem,
                                candidate_likes_to_fetch=500):
    """
    For each candidate, fetch their recent likes and compute overlap.
    candidates = [(did, data), ...]
    """
    total = len(candidates)
    completed = 0

    async def process_candidate(did):
        nonlocal completed
        their_likes = await fetch_user_likes(
            pds_client, sem, did, candidate_likes_to_fetch
        )
        completed += 1
        print(f"\r  Mutual scoring: {completed}/{total}", end="", flush=True)

        if not their_likes:
            return did, {"overlap": 0, "their_total": 0, "pct": 0.0}

        overlap = len(my_liked_uris & their_likes)
        pct = (overlap / len(their_likes)) * 100
        return did, {
            "overlap": overlap,
            "their_total": len(their_likes),
            "pct": pct,
        }

    results = await asyncio.gather(
        *[process_candidate(did) for did, _ in candidates]
    )
    print()
    return dict(results)


def compute_mutual_ranked(ranked, mutual_data):
    """
    Combine taste-match ranking with mutual overlap data.

    Returns [(did, mutual_score, co_likes, overlap), ...] sorted by mutual_score desc.
    """
    out = []
    for did, data in ranked:
        m = mutual_data.get(did, {})
        co_likes = data["co_likes"]
        overlap = m.get("overlap", 0)
        mutual_score = math.sqrt(co_likes * overlap) if overlap > 0 else 0.0
        out.append((did, mutual_score, co_likes, overlap))
    out.sort(key=lambda x: x[1], reverse=True)
    return out
