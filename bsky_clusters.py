"""
Bluesky Cluster Analysis + DM Report

Analyzes your co-rater graph to find:
  1. Taste clusters — distinct communities among people who like the same things as you
  2. Bridge accounts — people who span multiple clusters (interest connectors)

Sends the results as a DM to yourself. Designed to run weekly via cron.
"""

import asyncio
import time
from datetime import datetime, timezone

import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

from atproto import Client

from bsky_core import (
    login,
    make_async_clients,
    fetch_my_likes,
    compute_scores,
    fetch_profiles_async,
)

# ============================================================
# CONFIGURATION
# ============================================================

HANDLE = ""
APP_PASSWORD = ""

# DM recipient — Bluesky doesn't allow self-DMs, so set an alt account
# Leave empty to skip DM and just print/save the report
DM_RECIPIENT = "insider-trading.parisien.cc"

SEED_LIKES = 500
MAX_LIKERS_PER_POST = 500
CONCURRENCY = 20

# How many top co-raters to include in the cluster analysis
CLUSTER_POOL_SIZE = 150

# Target number of clusters (range to search for best fit)
CLUSTER_MIN = 3
CLUSTER_MAX = 10

# Minimum Jaccard similarity with a cluster to count as connected to it
BRIDGE_SIMILARITY_THRESHOLD = 0.05

# Max accounts to show per cluster in the DM
MAX_PER_CLUSTER = 10

# ============================================================
# END CONFIGURATION
# ============================================================


def now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def build_cooccurrence_matrix(co_rater_paths, top_dids):
    """
    Build a co-occurrence similarity matrix between co-raters.

    Instead of clustering on the sparse (users x posts) binary matrix,
    we compute how often each pair of co-raters appears on the same posts.
    This is much denser and better captures community structure.

    Returns a similarity matrix (n_users x n_users).
    """
    n = len(top_dids)
    did_to_idx = {did: i for i, did in enumerate(top_dids)}

    # Invert: for each post, which top candidates liked it?
    post_to_users = {}
    for did in top_dids:
        if did not in co_rater_paths:
            continue
        for post_uri in co_rater_paths[did]:
            post_to_users.setdefault(post_uri, set()).add(did_to_idx[did])

    # Build co-occurrence counts
    cooccur = np.zeros((n, n), dtype=np.float32)
    totals = np.zeros(n, dtype=np.float32)

    for post_uri, user_idxs in post_to_users.items():
        idxs = list(user_idxs)
        for i in idxs:
            totals[i] += 1
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                cooccur[idxs[i], idxs[j]] += 1
                cooccur[idxs[j], idxs[i]] += 1

    # Jaccard similarity: intersection / union
    similarity = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            intersection = cooccur[i, j]
            union = totals[i] + totals[j] - intersection
            if union > 0:
                sim = intersection / union
                similarity[i, j] = sim
                similarity[j, i] = sim

    np.fill_diagonal(similarity, 1.0)
    return similarity


def cluster_coraters(similarity, cluster_min, cluster_max):
    """
    Cluster co-raters from a similarity matrix.
    Converts to distance, runs hierarchical clustering, auto-picks best k.
    Returns cluster labels (1-indexed).
    """
    n = len(similarity)
    if n < 2:
        return np.ones(n, dtype=int)

    # Convert similarity to distance
    dist_square = 1.0 - similarity
    np.fill_diagonal(dist_square, 0)
    dist = squareform(dist_square, checks=False)
    dist = np.nan_to_num(dist, nan=1.0)

    Z = linkage(dist, method="average")

    best_k = cluster_min
    best_score = -1

    for k in range(cluster_min, min(cluster_max + 1, n)):
        trial_labels = fcluster(Z, t=k, criterion="maxclust")
        if len(set(trial_labels)) < 2:
            continue
        score = _silhouette(dist_square, trial_labels)
        print(f"    k={k}: silhouette={score:.3f}")
        if score > best_score:
            best_score = score
            best_k = k

    print(f"    Best k={best_k} (silhouette={best_score:.3f})")
    labels = fcluster(Z, t=best_k, criterion="maxclust")
    return labels


def _silhouette(dist_matrix, labels):
    """Compute mean silhouette score without sklearn."""
    n = len(labels)
    unique = np.unique(labels)
    if len(unique) < 2:
        return -1

    scores = np.zeros(n)
    for i in range(n):
        my_cluster = labels[i]
        same = [j for j in range(n) if labels[j] == my_cluster and j != i]
        if not same:
            scores[i] = 0
            continue
        a = np.mean(dist_matrix[i, same])
        b = np.inf
        for c in unique:
            if c == my_cluster:
                continue
            others = [j for j in range(n) if labels[j] == c]
            if others:
                b = min(b, np.mean(dist_matrix[i, others]))
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0

    return np.mean(scores)


def find_bridges(similarity, top_dids, labels, sim_threshold):
    """
    Find bridge accounts that have meaningful similarity with 2+ clusters.

    Returns [(did, connected_cluster_ids), ...] sorted by number of clusters desc.
    """
    unique_clusters = set(int(c) for c in labels)
    unique_clusters.discard(0)

    if len(unique_clusters) < 2:
        return []

    bridges = []
    for i, did in enumerate(top_dids):
        connected = []
        for cid in unique_clusters:
            # Average similarity to members of this cluster
            members = [j for j in range(len(labels)) if int(labels[j]) == cid and j != i]
            if not members:
                continue
            avg_sim = np.mean(similarity[i, members])
            if avg_sim >= sim_threshold:
                connected.append(cid)

        if len(connected) >= 2:
            bridges.append((did, connected))

    bridges.sort(key=lambda x: len(x[1]), reverse=True)
    return bridges


# ---------------------------------------------------------------------------
# DM sending
# ---------------------------------------------------------------------------

def send_dm(auth_client, recipient_handle, messages):
    """Send DM messages to a recipient."""
    from atproto import models, IdResolver

    dm_client = auth_client.with_bsky_chat_proxy()
    dm = dm_client.chat.bsky.convo

    # Resolve recipient DID
    resolver = IdResolver()
    recipient_did = resolver.handle.resolve(recipient_handle)
    if not recipient_did:
        print(f"  Could not resolve handle: {recipient_handle}")
        return

    convo = dm.get_convo_for_members(
        models.ChatBskyConvoGetConvoForMembers.Params(
            members=[recipient_did]
        ),
    ).convo

    for msg_text in messages:
        dm.send_message(
            models.ChatBskyConvoSendMessage.Data(
                convo_id=convo.id,
                message=models.ChatBskyConvoDefs.MessageInput(
                    text=msg_text,
                ),
            )
        )

    print(f"  Sent {len(messages)} DM(s) to @{recipient_handle}.")


def format_report(cluster_groups, bridges, profiles):
    """
    Format the cluster report into DM-sized messages (max ~950 chars each).
    """
    messages = []

    # Header
    header = f"Weekly Taste Clusters Report ({datetime.now().strftime('%B %d, %Y')})\n"
    header += f"{len(cluster_groups)} clusters found, {len(bridges)} bridge accounts\n"
    messages.append(header)

    # One message per cluster
    for cid, dids in sorted(cluster_groups.items()):
        lines = [f"Cluster {cid} ({len(dids)} accounts):"]
        for did in dids[:MAX_PER_CLUSTER]:
            p = profiles.get(did)
            handle = p.handle if p else did[:30]
            lines.append(f"  @{handle}")
        if len(dids) > MAX_PER_CLUSTER:
            lines.append(f"  ... and {len(dids) - MAX_PER_CLUSTER} more")

        msg = "\n".join(lines)
        # Split if too long
        if len(msg) > 950:
            msg = msg[:947] + "..."
        messages.append(msg)

    # Bridges message
    if bridges:
        lines = ["Bridge accounts (span multiple clusters):"]
        for did, connected in bridges[:15]:
            p = profiles.get(did)
            handle = p.handle if p else did[:30]
            cluster_str = ", ".join(str(c) for c in sorted(connected))
            lines.append(f"  @{handle} (clusters {cluster_str})")

        msg = "\n".join(lines)
        if len(msg) > 950:
            msg = msg[:947] + "..."
        messages.append(msg)
    else:
        messages.append("No bridge accounts found — your taste clusters are distinct!")

    return messages


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def async_main():
    print(f"\n[{now_iso()}] Bluesky Cluster Analysis starting...")

    # Login
    auth_client, my_did = login(HANDLE, APP_PASSWORD)

    # Fetch likes
    print(f"\n  Fetching last {SEED_LIKES} likes...")
    my_likes = fetch_my_likes(auth_client, SEED_LIKES)
    print(f"  Got {len(my_likes)} liked posts.")

    if not my_likes:
        print("  No likes found, skipping.")
        return

    # Score + get co-rater paths
    public_client, pds_client, sem = make_async_clients(CONCURRENCY)

    print(f"\n  Building co-rater graph...")
    start = time.time()
    scores, co_rater_paths = await compute_scores(
        my_did, my_likes, public_client, sem,
        max_likers_per_post=MAX_LIKERS_PER_POST,
    )
    print(f"  Found {len(scores)} co-raters in {time.time() - start:.0f}s.")

    # Take top candidates for clustering
    ranked = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)
    top_dids = [did for did, _ in ranked[:CLUSTER_POOL_SIZE]]

    print(f"\n  Clustering top {len(top_dids)} co-raters...")
    similarity = build_cooccurrence_matrix(co_rater_paths, top_dids)
    print(f"  Similarity matrix: {similarity.shape[0]} x {similarity.shape[1]}")

    labels = cluster_coraters(similarity, CLUSTER_MIN, CLUSTER_MAX)

    # Group by cluster
    cluster_groups = {}
    for i, did in enumerate(top_dids):
        cid = int(labels[i])
        if cid == 0:
            continue
        cluster_groups.setdefault(cid, []).append(did)

    n_clusters = len(cluster_groups)
    print(f"  Found {n_clusters} clusters.")

    for cid, members in sorted(cluster_groups.items()):
        print(f"    Cluster {cid}: {len(members)} accounts")

    # Find bridges
    print(f"\n  Finding bridge accounts...")
    bridges = find_bridges(similarity, top_dids, labels, BRIDGE_SIMILARITY_THRESHOLD)
    print(f"  Found {len(bridges)} bridge accounts.")

    # Fetch profiles
    all_dids = list(set(
        top_dids + [did for did, _ in bridges]
    ))
    print(f"\n  Fetching profiles...")
    profiles = await fetch_profiles_async(public_client, sem, all_dids)

    # Format and send DM
    messages = format_report(cluster_groups, bridges, profiles)

    print(f"\n  Report preview:")
    for msg in messages:
        print(f"    ---")
        for line in msg.split("\n"):
            print(f"    {line}")

    if DM_RECIPIENT:
        print(f"\n  Sending DM to @{DM_RECIPIENT}...")
        send_dm(auth_client, DM_RECIPIENT, messages)
    else:
        print(f"\n  No DM_RECIPIENT set, skipping DM.")

    print(f"\n  Done!")


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
