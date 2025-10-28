#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fetches GitHub issues and pull requests within a date range for specified repositories,
groups them into R&D projects using heuristics and LLM assistance, summarizes
the projects, and outputs a CSV report.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from dateutil.parser import isoparse
from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from tqdm import tqdm

# --- Constants ---
GITHUB_API_BASE = "https://api.github.com"
DEFAULT_MODEL = "gpt-4o"
DEFAULT_RATE_LIMIT_PAUSE = 1.0  # Seconds between OpenAI calls
MAX_LLM_RETRIES = 3
ITEMS_PER_PAGE = 100  # Max allowed by GitHub API

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --- Helper Functions ---


def parse_datetime(date_str: Optional[str]) -> Optional[datetime]:
    """Safely parse ISO format datetime strings."""
    if not date_str:
        return None
    try:
        # Ensure timezone-aware datetime objects for proper comparison
        dt = isoparse(date_str)
        if dt.tzinfo is None:
            # Assume UTC if no timezone is provided (GitHub uses UTC)
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        logger.warning(f"Could not parse date string: {date_str}")
        return None


def is_within_range(
    item_dt: Optional[datetime], start_dt: datetime, end_dt: datetime
) -> bool:
    """Check if a datetime falls within the specified range (inclusive)."""
    return item_dt and start_dt <= item_dt <= end_dt


def get_pr_details(
    pr_url: str, headers: Dict[str, str]
) -> Tuple[Optional[str], int, int]:
    """Fetch specific PR details (branch, additions, deletions)."""
    try:
        response = requests.get(pr_url, headers=headers)
        response.raise_for_status()
        pr_data = response.json()
        branch = pr_data.get("head", {}).get("ref")
        additions = pr_data.get("additions", 0)
        deletions = pr_data.get("deletions", 0)
        return branch, additions, deletions
    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to fetch PR details from {pr_url}: {e}")
        return None, 0, 0


def call_llm(
    client: OpenAI,
    prompt: str,
    system_prompt: str,
    model: str,
    retries: int = MAX_LLM_RETRIES,
    rate_limit_pause: float = DEFAULT_RATE_LIMIT_PAUSE,
    expect_json: bool = False,
) -> Optional[Dict[str, Any] | str]:
    """Call OpenAI Chat Completions API with retries and rate limiting."""
    last_exception = None
    for attempt in range(retries):
        try:
            request_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            }
            if expect_json:
                request_params["response_format"] = {"type": "json_object"}

            completion = client.chat.completions.create(
                **request_params)  # type: ignore

            response_content = completion.choices[0].message.content
            if response_content:
                if expect_json:
                    try:
                        return json.loads(response_content)
                    except json.JSONDecodeError as json_e:
                        logger.error(
                            f"LLM returned non-JSON response when JSON was expected: {json_e}")
                        logger.debug(
                            f"Invalid JSON content: {response_content}")
                        last_exception = json_e
                        # Don't retry on bad JSON, but let the loop continue if retries remain for other errors
                        continue  # Try next attempt if retries left, otherwise fail
                else:
                    # Return raw text if JSON was not expected
                    return response_content
            else:
                logger.warning("LLM returned empty content.")
                return None  # Return None for empty content regardless of expected format
        except (RateLimitError, APITimeoutError) as e:
            wait_time = (2**attempt) * rate_limit_pause
            logger.warning(
                f"LLM API {type(e).__name__}. Retrying in {wait_time:.2f} seconds..."
            )
            time.sleep(wait_time)
            last_exception = e
        except (APIError, json.JSONDecodeError) as e:
            logger.error(f"LLM API error or invalid JSON: {e}")
            last_exception = e
            break  # Don't retry on persistent API errors or bad JSON
        except Exception as e:
            logger.error(f"Unexpected error calling LLM: {e}")
            last_exception = e
            break  # Don't retry on unexpected errors

    logger.error(f"LLM call failed after {retries} attempts: {last_exception}")
    # Ensure None is returned on failure
    return None

# --- Cache Helper Functions ---


CACHE_DIR = Path("cache")


def _generate_cache_path(repos: List[str], start_date: str, end_date: str) -> Path:
    """Generates a consistent cache file path based on inputs."""
    sorted_repos_str = "-".join(sorted([r.lower() for r in repos]))
    params_str = f"{sorted_repos_str}_{start_date}_{end_date}"
    # Use SHA256 hash for a clean and unique filename
    hasher = hashlib.sha256()
    hasher.update(params_str.encode('utf-8'))
    cache_filename = f"github_activity_{hasher.hexdigest()}.json"
    return CACHE_DIR / cache_filename


def _save_to_cache(data: List[Dict[str, Any]], path: Path):
    """Saves fetched data to a JSON cache file, serializing datetimes."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        serializable_data = []
        for item in data:
            serializable_item = item.copy()
            if isinstance(serializable_item.get("created_at"), datetime):
                serializable_item["created_at"] = serializable_item["created_at"].isoformat(
                )
            if isinstance(serializable_item.get("closed_at"), datetime):
                serializable_item["closed_at"] = serializable_item["closed_at"].isoformat(
                )
            serializable_data.append(serializable_item)

        with open(path, "w", encoding='utf-8') as f:
            json.dump(serializable_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved fetched data to cache: {path}")
    except IOError as e:
        logger.error(f"Failed to write cache file {path}: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during cache save: {e}")


def _load_from_cache(path: Path) -> Optional[List[Dict[str, Any]]]:
    """Loads and deserializes data from a JSON cache file."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding='utf-8') as f:
            cached_data = json.load(f)

        # Deserialize datetime strings back to datetime objects
        deserialized_data = []
        for item in cached_data:
            item["created_at"] = parse_datetime(item.get("created_at"))
            item["closed_at"] = parse_datetime(item.get("closed_at"))
            deserialized_data.append(item)

        logger.info(f"Loaded data from cache: {path}")
        return deserialized_data
    except (IOError, json.JSONDecodeError, TypeError) as e:
        logger.warning(
            f"Failed to load or parse cache file {path}: {e}. Refetching.")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred during cache load: {e}")
        return None

# --- Core Workflow Functions ---


def fetch_github_activity(
    repos: List[str], start_date: str, end_date: str, token: str
) -> List[Dict[str, Any]]:
    """Fetch all issues and PRs for the given repos within the date range."""
    # --- Caching Logic ---
    cache_path = _generate_cache_path(repos, start_date, end_date)
    cached_data = _load_from_cache(cache_path)
    if cached_data is not None:
        return cached_data
    # --- End Caching Logic ---

    all_items = []
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    start_dt = parse_datetime(start_date).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    end_dt = parse_datetime(end_date).replace(
        hour=23, minute=59, second=59, microsecond=999999
    )

    if not start_dt or not end_dt:
        raise ValueError("Invalid start or end date provided.")

    logger.info(
        f"Fetching issues/PRs created or closed between {start_date} and {end_date}"
    )

    for repo in tqdm(repos, desc="Processing Repos"):
        owner, repo_name = repo.split("/")
        # Fetch all issues (including PRs) regardless of state, created since beginning of time
        # We will filter by date range locally. Fetching 'since' start_date might miss
        # items created before start_date but closed within the range.
        # Fetching all is less efficient but ensures correctness for the date logic.
        # Using state=all to get both open and closed items.
        url = f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}/issues"
        params = {"state": "all", "per_page": ITEMS_PER_PAGE,
                  "page": 1}  # Fetch all items, filter locally

        logger.info(f"Fetching items for {repo}...")
        repo_items_count = 0
        while url:
            try:
                logger.debug(f"Fetching items for {repo} from {url}...")
                response = requests.get(url, headers=headers, params=params)
                response.raise_for_status()
                items = response.json()
                if not items:
                    break  # No more items on this page or repo

                repo_items_count += len(items)

                for item in items:
                    created_at = parse_datetime(item.get("created_at"))
                    closed_at = parse_datetime(item.get("closed_at"))

                    # Check if the item is relevant to the date range
                    created_in_range = is_within_range(
                        created_at, start_dt, end_dt)
                    closed_in_range = is_within_range(
                        closed_at, start_dt, end_dt)

                    if created_in_range or closed_in_range:
                        is_pr = "pull_request" in item
                        branch, insertions, deletions = None, 0, 0
                        if is_pr and item.get("pull_request", {}).get("url"):
                            # Fetch detailed PR info only if it's a PR
                            branch, insertions, deletions = get_pr_details(
                                item["pull_request"]["url"], headers
                            )
                            # Small delay to avoid secondary rate limits
                            time.sleep(0.1)

                        all_items.append(
                            {
                                "number": item["number"],
                                "title": item.get("title", ""),
                                # Ensure body is not None
                                "body": item.get("body", "") or "",
                                "labels": [label["name"] for label in item.get("labels", [])],
                                "author": item.get("user", {}).get("login"),
                                "branch": branch,
                                "insertions": insertions,
                                "deletions": deletions,
                                "created_at": created_at,
                                "closed_at": closed_at,
                                "html_url": item.get("html_url"),
                                "repo": repo,
                                "is_pr": is_pr,
                            }
                        )

                # Handle pagination
                if "next" in response.links:
                    url = response.links["next"]["url"]
                    params = None  # URL includes params
                else:
                    url = None

            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 404:
                    logger.error(
                        f"Repository {repo} not found or access denied.")
                    url = None  # Stop pagination for this repo
                elif e.response.status_code == 403:
                    logger.error(
                        f"Rate limit hit or forbidden access for {repo}. Headers: {e.response.headers}")
                    # Implement more robust backoff if needed
                    wait_time = int(e.response.headers.get("Retry-After", 60))
                    logger.info(
                        f"Waiting for {wait_time} seconds due to rate limit...")
                    time.sleep(wait_time)
                    # Retry the same URL without changing 'url' or 'params'
                else:
                    logger.error(f"HTTP error fetching data for {repo}: {e}")
                    url = None  # Stop pagination for this repo on other errors
            except requests.exceptions.RequestException as e:
                logger.error(f"Network error fetching data for {repo}: {e}")
                # Implement retry logic here if desired
                # Simple wait before potentially retrying or stopping
                time.sleep(5)
                # For simplicity, we stop pagination on network errors here.
                url = None
            except Exception as e:
                logger.error(
                    f"An unexpected error occurred while fetching for {repo}: {e}")
                url = None  # Stop processing this repo

        logger.info(
            f"Fetched {repo_items_count} total items from {repo}, kept {len([i for i in all_items if i['repo'] == repo])} within date range.")

    logger.info(f"Total relevant items fetched: {len(all_items)}")

    # --- Save to Cache Before Returning ---
    _save_to_cache(all_items, cache_path)
    # --- End Save to Cache ---

    return all_items


def heuristic_grouping(
    items: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Group items based on labels and branch names."""
    groups: Dict[str, List[Dict[str, Any]]] = {"unclassified": []}
    project_label_re = re.compile(r"^project:(\S+)$")
    proj_branch_re = re.compile(
        r"^(?:proj|feature)/([a-zA-Z0-9_-]+)", re.IGNORECASE)

    logger.info("Applying heuristic grouping...")
    for item in items:
        project_name = None
        # 1. Check labels
        for label in item["labels"]:
            match = project_label_re.match(label)
            if match:
                project_name = match.group(1)
                break

        # 2. Check branch name (if PR and no project label)
        if not project_name and item["is_pr"] and item["branch"]:
            match = proj_branch_re.match(item["branch"])
            if match:
                project_name = match.group(
                    1).lower().replace("_", "-")  # Normalize

        # 3. Assign to group or unclassified
        target_group = project_name if project_name else "unclassified"
        if target_group not in groups:
            groups[target_group] = []
        groups[target_group].append(item)

    logger.info(
        f"Heuristic grouping done. Found {len(groups) - 1} potential projects.")
    logger.info(
        f"{len(groups.get('unclassified', []))} items remain unclassified.")
    return groups


def refine_with_llm(
    unclassified_items: List[Dict[str, Any]],
    openai_key: str,
    model: str,
    rate_limit_pause: float,
) -> Dict[str, List[int]]:
    """Use LLM to group remaining unclassified items."""
    if not unclassified_items:
        return {}

    logger.info(
        f"Attempting LLM refinement for {len(unclassified_items)} items...")
    client = OpenAI(api_key=openai_key)

    # Prepare prompt data (consider token limits if list is huge)
    # For simplicity, sending all at once. Split into batches if needed.
    prompt_data = [
        f"- Item {item['number']} ({'PR' if item['is_pr'] else 'Issue'}): {item['title']}"
        for item in unclassified_items
    ]
    prompt = (
        "Group the following GitHub issues/PRs into high-level R&D projects "
        "based on their titles. Focus on common themes and functionalities. "
        "Return ONLY JSON in the format: { \"project_name\": [item_number1, item_number2, ...], ... }. "
        "Group items into specific, granular R&D projects. Use concise, descriptive project names (e.g., 'Data-Pipeline-Upgrade', 'Auth-System-Refactor').\n\n"
        + "\n".join(prompt_data)
    )
    system_prompt = (
        "You are a classification assistant specializing in software R&D projects. "
        "Analyze the provided list of GitHub issue/PR titles and numbers. "
        "Group them into logical projects based on shared goals or features. "
        "Output ONLY a valid JSON object where keys are project names and values are lists of corresponding item numbers. "
        "Do not include any explanations or introductory text outside the JSON structure. "
        "Identify distinct R&D efforts, even if they are small. Prefer more specific projects over fewer broad ones."
    )

    logger.info(
        f"Sending {len(unclassified_items)} items to {model} for classification.")
    ai_result_raw = call_llm(
        client, prompt, system_prompt, model, rate_limit_pause=rate_limit_pause, expect_json=True
    )

    # Ensure the result is a dictionary before proceeding
    if ai_result_raw and isinstance(ai_result_raw, dict):
        ai_result = ai_result_raw  # Already validated as dict by type hint/check
        logger.info(f"LLM returned {len(ai_result)} potential projects.")
        # Validate structure (simple check)
        validated_result = {}
        for key, value in ai_result.items():
            if isinstance(key, str) and isinstance(value, list) and all(isinstance(i, int) for i in value):
                validated_result[key] = value
            else:
                logger.warning(
                    f"LLM returned invalid structure for project '{key}'. Skipping.")
        return validated_result
    else:
        logger.warning("LLM refinement failed or returned invalid format.")
        return {}


def merge_and_cleanup_groups(
    heuristic_groups: Dict[str, List[Dict[str, Any]]],
    ai_groups: Dict[str, List[int]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Merge AI results into heuristic groups and clean up small groups."""
    final_groups = heuristic_groups.copy()
    unclassified = final_groups.pop("unclassified", [])
    # Map numbers to items
    item_map = {item["number"]: item for item in unclassified}

    logger.info("Merging AI groups with heuristic groups...")
    ai_classified_numbers = set()
    for project_name, item_numbers in ai_groups.items():
        if project_name not in final_groups:
            final_groups[project_name] = []
        for number in item_numbers:
            if number in item_map:
                final_groups[project_name].append(item_map[number])
                ai_classified_numbers.add(number)
            else:
                logger.warning(
                    f"AI classified item number {number}, but it wasn't found in the unclassified list.")

    # Add remaining unclassified items (not grouped by AI) to Misc
    misc_group_name = "Misc R&D Spikes"
    if misc_group_name not in final_groups:
        final_groups[misc_group_name] = []

    for item in unclassified:
        if item["number"] not in ai_classified_numbers:
            final_groups[misc_group_name].append(item)

    # Cleanup: Merge groups with < 2 items into Misc
    logger.info("Cleaning up small project groups...")
    keys_to_merge = [
        name for name, items in final_groups.items() if len(items) < 2 and name != misc_group_name
    ]
    for name in keys_to_merge:
        logger.info(
            f"Merging small project '{name}' into '{misc_group_name}'.")
        final_groups[misc_group_name].extend(final_groups.pop(name))

    # Remove empty Misc group if nothing ended up there
    if not final_groups.get(misc_group_name):
        final_groups.pop(misc_group_name, None)

    logger.info(f"Final grouping resulted in {len(final_groups)} projects.")
    return final_groups


def summarize_projects(
    project_groups: Dict[str, List[Dict[str, Any]]],
    openai_key: str,
    model: str,
    end_date_str: str,
    rate_limit_pause: float,
) -> List[Dict[str, Any]]:
    """Summarize each project using LLM and calculate stats."""
    summaries = []
    client = OpenAI(api_key=openai_key)
    end_dt = parse_datetime(end_date_str).replace(
        hour=23, minute=59, second=59, microsecond=999999
    )

    logger.info(f"Summarizing {len(project_groups)} projects using {model}...")

    for name, items in tqdm(project_groups.items(), desc="Summarizing Projects"):
        if not items:
            continue

        # Calculate stats
        pr_count = sum(1 for item in items if item["is_pr"])
        issue_count = len(items) - pr_count
        total_insertions = sum(item["insertions"]
                               for item in items if item["is_pr"])
        total_deletions = sum(item["deletions"]
                              for item in items if item["is_pr"])
        loc_changed = total_insertions + total_deletions

        all_dates = [d for item in items for d in [
            item['created_at'], item['closed_at']] if d]
        if not all_dates:
            logger.warning(f"Project '{name}' has no valid dates. Skipping.")
            continue

        first_activity = min(d for d in all_dates if d)
        last_activity = max(d for d in all_dates if d)

        all_closed = all(item["closed_at"] is not None for item in items)
        completed_by_end_date = all_closed and all(
            item["closed_at"] <= end_dt for item in items if item["closed_at"])

        # Prepare LLM prompt input
        item_details = []
        for item in items:
            type_str = "PR" if item["is_pr"] else "Issue"
            title = item['title']
            body_snippet = (
                item['body'][:200] + '...') if item['body'] and len(item['body']) > 200 else item['body']
            item_details.append(
                f"- {type_str} {item['number']}: {title}\n  Body Snippet: {body_snippet or 'N/A'}")

        prompt = (
            f"Project Name: {name}\n\n"
            f"GitHub Items (Issues/PRs):\n" + "\n".join(item_details) + "\n\n"
            f"Stats: {pr_count} PRs, {issue_count} issues, ~{loc_changed} LOC changed.\n\n"
            "Task: Summarize this R&D project in 3-5 concise sentences. "
            "Mention the primary goals, the type of R&D work undertaken (e.g., exploration, implementation, refactoring), "
            "and briefly reference the scale of engineer effort using the provided stats. "
            "Focus on the 'what' and 'why' of the project based on the item titles and bodies."
        )
        system_prompt = (
            "You are a technical writer summarizing R&D projects based on GitHub activity. "
            "Provide a clear, concise summary (3-5 sentences) highlighting the project's purpose and work performed. "
            "Output only the summary text."
        )

        logger.debug(f"Requesting summary for project: {name}")
        summary_text = "Summary generation failed."  # Default text
        llm_response_raw = call_llm(
            # Expect plain text
            client, prompt, system_prompt, model, rate_limit_pause=rate_limit_pause, expect_json=False
        )

        # Extract summary text carefully - expecting plain text string now
        if llm_response_raw and isinstance(llm_response_raw, str):
            summary_text = llm_response_raw
        elif llm_response_raw:  # If it's some other truthy value, log it
            logger.warning(
                f"Unexpected LLM response type for summary of {name}: {type(llm_response_raw)}. Content: {llm_response_raw}")

        # Format completion status
        if completed_by_end_date:
            completion_status = "Completed"
        else:
            projected_completion = last_activity + timedelta(days=30)
            completion_status = f"In Progress (Est. {projected_completion.strftime('%Y-%m-%d')})"

        summaries.append(
            {
                "Project Name": name,
                "Description": summary_text.strip(),
                "First Activity": first_activity.strftime("%Y-%m-%d"),
                "Last Activity": last_activity.strftime("%Y-%m-%d"),
                "Completion Status": completion_status,
                "_raw_items": items  # Keep raw items if needed for JSON dump
            }
        )
        # Respect rate limit between summarization calls
        time.sleep(rate_limit_pause)

    logger.info("Project summarization complete.")
    return summaries


def generate_output(
    summarized_data: List[Dict[str, Any]],
    all_fetched_items: List[Dict[str, Any]],
    final_groups: Dict[str, List[Dict[str, Any]]],
    output_basename: str,
    dry_run: bool,
    save_json: bool,
):
    """Generate CSV and optional JSON output."""
    df_data = []
    for project in summarized_data:
        df_data.append({
            "A Project Name": project["Project Name"],
            "B 3-5 sentence description (R&D attribution + goals)": project["Description"],
            "C First + last activity dates (YYYY-MM-DD)": f"{project['First Activity']} / {project['Last Activity']}",
            "D Completed? If not, projected completion date (last_activity + 30 days)": project["Completion Status"],
        })

    df = pd.DataFrame(df_data)

    if dry_run:
        logger.info("--- Dry Run Output ---")
        print(df.to_string(index=False))
        logger.info("--- End Dry Run ---")
    else:
        csv_filename = f"{output_basename}.csv"
        try:
            df.to_csv(csv_filename, index=False, encoding='utf-8')
            logger.info(f"Report saved to {csv_filename}")
        except IOError as e:
            logger.error(f"Failed to write CSV file {csv_filename}: {e}")

    if save_json:
        json_filename = f"{output_basename}_details.json"
        output_json_data = {
            "all_fetched_items": [
                {k: (v.isoformat() if isinstance(v, datetime) else v)
                 for k, v in item.items() if k != '_raw_items'}
                for item in all_fetched_items
            ],
            "project_grouping": {
                project_name: [item['number'] for item in items]
                for project_name, items in final_groups.items()
            },
            "project_summaries": [
                {k: v for k, v in summary.items() if k != '_raw_items'}
                for summary in summarized_data
            ]
        }
        try:
            with open(json_filename, "w", encoding='utf-8') as f:
                json.dump(output_json_data, f, indent=2, ensure_ascii=False)
            logger.info(f"Detailed JSON data saved to {json_filename}")
        except IOError as e:
            logger.error(f"Failed to write JSON file {json_filename}: {e}")


# --- Main Execution ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate R&D Project Report from GitHub Activity.")
    parser.add_argument(
        "--repos",
        required=True,
        help="Comma-separated list of GitHub repositories (e.g., owner/repo1,owner/repo2)",
    )
    parser.add_argument(
        "--start", required=True, help="Start date in ISO format (e.g., 2024-01-01)"
    )
    parser.add_argument(
        "--end", required=True, help="End date in ISO format (e.g., 2024-12-31)"
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("GITHUB_TOKEN"),
        help="GitHub Personal Access Token (PAT). Reads from GITHUB_TOKEN env var if not set.",
    )
    parser.add_argument(
        "--openai-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="OpenAI API Key. Reads from OPENAI_API_KEY env var if not set.",
    )
    parser.add_argument(
        "--save-json", action="store_true", help="Save detailed raw data and groupings to a JSON file."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print summary report to stdout instead of saving CSV."
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"OpenAI model name (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=DEFAULT_RATE_LIMIT_PAUSE,
        help=f"Seconds to pause between OpenAI API calls (default: {DEFAULT_RATE_LIMIT_PAUSE})",
    )
    parser.add_argument(
        "--output-basename",
        default=None,
        help="Basename for output files (e.g., 'rnd_report'). Defaults to 'rnd_projects_<end_year>'.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )

    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)
        # Enable openai library debug logs too
        logging.getLogger("openai").setLevel(logging.DEBUG)

    # --- Input Validation ---
    if not args.token:
        logger.error(
            "GitHub token not provided via --token or GITHUB_TOKEN env var.")
        exit(1)
    if not args.openai_key:
        logger.error(
            "OpenAI API key not provided via --openai-key or OPENAI_API_KEY env var.")
        exit(1)

    try:
        repos_list = [repo.strip()
                      for repo in args.repos.split(",") if repo.strip()]
        if not all("/" in repo for repo in repos_list):
            raise ValueError("Invalid repo format. Use 'owner/repo'.")
    except Exception as e:
        logger.error(f"Invalid --repos format: {e}")
        exit(1)

    try:
        # Basic validation, detailed parsing happens in functions
        parse_datetime(args.start)
        parse_datetime(args.end)
        end_year = parse_datetime(args.end).year
    except Exception as e:
        logger.error(f"Invalid date format for --start or --end: {e}")
        exit(1)

    output_basename = args.output_basename or f"rnd_projects_{end_year}"

    # --- Execute Workflow ---
    try:
        logger.info("Starting R&D report generation...")

        # 1. Fetch activity
        all_items = fetch_github_activity(
            repos_list, args.start, args.end, args.token)
        if not all_items:
            logger.warning(
                "No relevant GitHub activity found in the specified date range.")
            exit(0)

        # 2. Initial heuristic grouping
        heuristic_groups = heuristic_grouping(all_items)
        unclassified = heuristic_groups.get("unclassified", [])

        # 3. AI refinement
        ai_groups = {}
        if unclassified:
            ai_groups = refine_with_llm(
                unclassified, args.openai_key, args.model, args.rate_limit
            )
        else:
            logger.info(
                "No items were left unclassified after heuristic grouping.")

        # 4. Merge and Cleanup
        final_groups = merge_and_cleanup_groups(heuristic_groups, ai_groups)
        if not final_groups:
            logger.warning(
                "No projects could be formed after grouping and cleanup.")
            exit(0)

        # 5. Project summarization (AI + stats)
        summarized_projects = summarize_projects(
            final_groups, args.openai_key, args.model, args.end, args.rate_limit
        )

        # 6. Write outputs
        generate_output(
            summarized_projects,
            all_items,  # Pass original fetched items for JSON dump
            final_groups,  # Pass final groups for JSON dump
            output_basename,
            args.dry_run,
            args.save_json
        )

        logger.info("R&D report generation finished successfully.")

    except Exception as e:
        logger.exception(
            f"An error occurred during report generation: {e}", exc_info=True)
        exit(1)
