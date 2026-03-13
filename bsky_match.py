"""
Bluesky Taste Match Finder

Finds accounts whose likes overlap most with yours using collaborative filtering,
inspired by the For You feed algorithm by @spacecowboy17.bsky.social.

Outputs two tables:
  1. Your top taste matches (who likes the same stuff as you)
  2. Mutual closeness (accounts where the match goes both ways)
"""

import asyncio
import time
import math
import sys
from collections import defaultdict
from atproto import Client, AsyncClient

# ============================================================
# CONFIGURATION — edit these values
# ============================================================

HANDLE = ""
APP_PASSWORD = ""

# How many of your recent likes to use as seeds
SEED_LIKES = 500

# Max likers to fetch per post (caps pagination on viral posts)
MAX_LIKERS_PER_POST = 500

# How many top candidates to evaluate for mutual scoring
TOP_N = 20

# How many of each candidate's recent likes to fetch for mutual scoring
CANDIDATE_LIKES_TO_FETCH = 500

# Max concurrent requests to the public API
CONCURRENCY = 20

# ============================================================
# END CONFIGURATION
# ============================================================


def create_clients():
    """Create authenticated client (sync, for login) + info about async clients."""
    auth_client = Client()
    auth_client.login(HANDLE, APP_PASSWORD)
    print(f"  Logged in as {auth_client.me.handle} ({auth_client.me.did})")
    return auth_client


def fetch_my_likes(auth_client, limit):
    """Fetch the user's recent liked post URIs (authenticated, sync)."""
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
    """Fetch a user's recent liked post URIs via listRecords on PDS (async, unauthenticated)."""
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


async def compute_scores(my_did, my_likes, public_client, sem):
    """
    Build the co-rater graph and score each candidate using parallel API calls.

    Scoring uses probability normalization (like For You):
      For each seed post with N co-likers, each co-liker gets weight 1/N.

    Final score = sum of path weights * num_paths ^ 0.3 / popularity ^ 0.2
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
            public_client, sem, post_uri, MAX_LIKERS_PER_POST
        )

        completed += 1
        print(
            f"\r  Scanning co-likers: {completed}/{total} "
            f"(last post had {popularity} likes, {len(likers)} fetched)",
            end="",
            flush=True,
        )

        return post_uri, popularity, author_did, likers

    # Run all post-liker fetches in parallel (semaphore limits concurrency)
    results = await asyncio.gather(*[process_post(item) for item in my_likes])

    print()

    # Process results sequentially (dict building is fast)
    for post_uri, popularity, author_did, likers in results:
        post_popularity[post_uri] = popularity

        # Treat post author as having liked their own post (like For You does)
        liker_set = set(likers)
        if author_did != my_did and author_did not in liker_set:
            likers.append(author_did)

        n_likers = max(len(likers), 1)

        for liker_did in likers:
            if liker_did == my_did:
                continue
            weight = 1.0 / n_likers
            co_rater_paths[liker_did][post_uri] += weight

    # Score each candidate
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

    return scores


async def compute_mutual_scores(my_liked_uris, candidates, pds_client, sem):
    """
    For each candidate, fetch their recent likes in parallel and compute
    how highly *you* would rank for *them*.
    """
    total = len(candidates)
    completed = 0

    async def process_candidate(did):
        nonlocal completed
        their_likes = await fetch_user_likes(
            pds_client, sem, did, CANDIDATE_LIKES_TO_FETCH
        )
        completed += 1
        print(
            f"\r  Mutual scoring: {completed}/{total}",
            end="",
            flush=True,
        )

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


def print_table_1(ranked, profiles):
    """Print the top taste matches table."""
    print()
    print("=" * 72)
    print("  YOUR TOP TASTE MATCHES")
    print("  (People who like the same things as you)")
    print("=" * 72)
    print(
        f"  {'#':>3}  {'Handle':<35} {'Co-likes':>8}  {'Score':>8}"
    )
    print("  " + "-" * 68)

    for i, (did, data) in enumerate(ranked, 1):
        profile = profiles.get(did)
        handle = profile.handle if profile else did[:30]
        display = profile.display_name if profile and profile.display_name else ""
        label = f"@{handle}"
        if display:
            label = f"{display} (@{handle})"
        if len(label) > 35:
            label = label[:32] + "..."

        print(
            f"  {i:>3}  {label:<35} {data['co_likes']:>8}  "
            f"{data['score']:>8.4f}"
        )

    print()


def print_table_2(ranked, mutual_data, profiles):
    """Print the mutual closeness table."""
    print()
    print("=" * 80)
    print("  MUTUAL CLOSENESS")
    print("  (How close are you to each other?)")
    print("=" * 80)
    print(
        f"  {'#':>3}  {'Handle':<30} {'They->You':>10} {'You->Them':>10} "
        f"{'Mutual':>10}"
    )
    print(
        f"  {'':>3}  {'':.<30} {'(co-likes)':>10} {'(overlap)':>10} "
        f"{'Score':>10}"
    )
    print("  " + "-" * 76)

    mutual_ranked = []
    for did, data in ranked:
        m = mutual_data.get(did, {})
        they_to_you = data["co_likes"]
        you_to_them = m.get("overlap", 0)
        mutual_score = math.sqrt(they_to_you * you_to_them) if you_to_them > 0 else 0
        mutual_ranked.append((did, data, m, they_to_you, you_to_them, mutual_score))

    mutual_ranked.sort(key=lambda x: x[5], reverse=True)

    for i, (did, data, m, they_you, you_them, mscore) in enumerate(mutual_ranked, 1):
        profile = profiles.get(did)
        handle = profile.handle if profile else did[:25]
        label = f"@{handle}"
        if len(label) > 30:
            label = label[:27] + "..."

        their_total = m.get("their_total", "?")
        overlap_detail = f"{you_them}/{their_total}" if their_total != "?" else "?"

        marker = ""
        if mscore > 0:
            if you_them >= 10:
                marker = " ** strong"
            elif you_them >= 5:
                marker = " * good"

        print(
            f"  {i:>3}  {label:<30} {they_you:>10} {overlap_detail:>10} "
            f"{mscore:>10.2f}{marker}"
        )

    print()


async def async_main():
    print()
    print("=" * 50)
    print("  BLUESKY TASTE MATCH FINDER")
    print("=" * 50)
    print()

    # --- Step 1: Login (sync) ---
    print("[1/5] Logging in...")
    auth_client = create_clients()
    my_did = auth_client.me.did

    # --- Step 2: Fetch my likes (sync, authenticated) ---
    print(f"\n[2/5] Fetching your last {SEED_LIKES} likes...")
    my_likes = fetch_my_likes(auth_client, SEED_LIKES)
    print(f"  Got {len(my_likes)} liked posts.")

    if not my_likes:
        print("  No likes found. Like some posts and try again!")
        sys.exit(1)

    my_liked_uris = {item.post.uri for item in my_likes}

    # Create async clients for parallel work
    # Public AppView — for getLikes, getProfiles (generous rate limits)
    public_client = AsyncClient(base_url="https://public.api.bsky.app")
    # PDS — for listRecords (not available on public AppView)
    pds_client = AsyncClient(base_url="https://bsky.social")

    sem = asyncio.Semaphore(CONCURRENCY)

    # --- Step 3: Build co-rater graph (parallel) ---
    print(f"\n[3/5] Building co-rater graph ({CONCURRENCY} parallel requests)...")
    start = time.time()
    scores = await compute_scores(my_did, my_likes, public_client, sem)
    elapsed = time.time() - start
    print(f"  Found {len(scores)} co-raters in {elapsed:.0f}s.")

    # --- Step 4: Rank and display top matches ---
    ranked = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)[:TOP_N]
    top_dids = [did for did, _ in ranked]

    print(f"\n[4/5] Fetching profiles for top {len(top_dids)} matches...")
    profiles = await fetch_profiles_async(public_client, sem, top_dids)

    print_table_1(ranked, profiles)

    # --- Step 5: Mutual scoring (parallel) ---
    print(
        f"[5/5] Computing mutual closeness for top {TOP_N} candidates ({CONCURRENCY} parallel)..."
    )
    start = time.time()
    mutual_data = await compute_mutual_scores(my_liked_uris, ranked, pds_client, sem)
    elapsed = time.time() - start
    print(f"  Mutual scoring done in {elapsed:.0f}s.")

    print_table_2(ranked, mutual_data, profiles)

    print("Done! Happy matching :)")
    print()


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
