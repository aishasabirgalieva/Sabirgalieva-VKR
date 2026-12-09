from __future__ import annotations

from datetime import datetime, timedelta
import argparse

import numpy as np
import pandas as pd

def generate_corporate_activity(
    n_users: int = 180,
    days: int = 30,
    seed: int = 42,
    scenario_mix: dict | None = None,
    include_labels: bool = True,
    missing_rate: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 9, 1)
    rows = []
    departments = ["finance", "hr", "it", "sales", "ops"]
    if scenario_mix is None:
        scenario_mix = {
            "normal": 0.93,
            "offhours_login": 0.025,
            "data_exfil": 0.02,
            "privilege_abuse": 0.015,
            "credential_abuse": 0.01,
        }
    total = sum(scenario_mix.values())
    scenario_probs = {k: v / total for k, v in scenario_mix.items()}
    scenario_names = list(scenario_probs.keys())
    probs = list(scenario_probs.values())

    user_profiles = []
    for i in range(n_users):
        dept = departments[i % len(departments)]
        base_logins = rng.integers(1, 5)
        base_files = rng.integers(20, 120) if dept != "hr" else rng.integers(10, 60)
        base_download = rng.uniform(20, 300) if dept in ("it", "finance") else rng.uniform(5, 120)
        base_upload = rng.uniform(1, 20)
        base_session = rng.uniform(30, 250)
        privileged = 1 if dept == "it" and rng.random() < 0.35 else 0
        user_profiles.append(
            {
                "user_id": f"U{i + 1:03d}",
                "department": dept,
                "base_logins": base_logins,
                "base_files": base_files,
                "base_download_mb": base_download,
                "base_upload_mb": base_upload,
                "base_session_min": base_session,
                "privileged_user": privileged,
                "usual_country_count": 1 if rng.random() < 0.95 else 2,
            }
        )

    for d in range(days):
        ts = start + timedelta(days=d)
        weekday = ts.weekday()
        weekend_factor = 0.55 if weekday >= 5 else 1.0
        for p in user_profiles:
            scen = rng.choice(scenario_names, p=probs)
            label = 0
            attack_type = "normal"
            login_count = max(1, int(rng.normal(p["base_logins"] * weekend_factor, 0.8)))
            failed_logins = max(0, int(rng.poisson(0.3)))
            files_accessed = max(1, int(rng.normal(p["base_files"] * weekend_factor, p["base_files"] * 0.15)))
            bytes_downloaded_mb = max(0.1, rng.normal(p["base_download_mb"] * weekend_factor, p["base_download_mb"] * 0.2))
            bytes_uploaded_mb = max(0.1, rng.normal(p["base_upload_mb"] * weekend_factor, p["base_upload_mb"] * 0.25))
            session_minutes = max(5, rng.normal(p["base_session_min"] * weekend_factor, 25))
            off_hours_actions = max(0, int(rng.poisson(0.1 if weekday < 5 else 0.5)))
            privilege_events = max(0, int(rng.poisson(0.2 if p["privileged_user"] else 0.05)))
            countries_count = p["usual_country_count"]
            new_device = int(rng.random() < 0.03)

            if rng.random() < 0.03 and scen == "normal":
                files_accessed = int(files_accessed * rng.uniform(1.2, 1.6))
                bytes_downloaded_mb = float(bytes_downloaded_mb * rng.uniform(1.3, 1.8))
                new_device = 1 if rng.random() < 0.2 else new_device

            if scen == "offhours_login":
                label = 1
                attack_type = scen
                off_hours_actions += int(rng.integers(4, 12))
                login_count += int(rng.integers(2, 6))
                failed_logins += int(rng.integers(2, 5))
                countries_count = int(rng.integers(2, 4))
                session_minutes *= rng.uniform(1.1, 1.6)
                new_device = 1
            elif scen == "data_exfil":
                label = 1
                attack_type = scen
                files_accessed = int(files_accessed * rng.uniform(2.5, 4.5))
                bytes_downloaded_mb *= rng.uniform(3.0, 6.0)
                bytes_uploaded_mb *= rng.uniform(3.0, 10.0)
                off_hours_actions += int(rng.integers(1, 5))
                countries_count = max(countries_count, int(rng.integers(1, 3)))
            elif scen == "privilege_abuse":
                label = 1
                attack_type = scen
                privilege_events += int(rng.integers(3, 8))
                failed_logins += int(rng.integers(1, 4))
                session_minutes *= rng.uniform(1.2, 1.8)
                if p["privileged_user"] == 0 and rng.random() < 0.7:
                    new_device = 1
            elif scen == "credential_abuse":
                label = 1
                attack_type = scen
                login_count += int(rng.integers(3, 7))
                failed_logins += int(rng.integers(6, 12))
                countries_count = int(rng.integers(2, 5))
                session_minutes *= rng.uniform(0.8, 1.4)
                off_hours_actions += int(rng.integers(2, 7))
                new_device = 1

            rows.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d"),
                    "user_id": p["user_id"],
                    "department": p["department"],
                    "login_count": int(login_count),
                    "failed_logins": int(failed_logins),
                    "files_accessed": int(files_accessed),
                    "bytes_downloaded_mb": round(float(bytes_downloaded_mb), 2),
                    "bytes_uploaded_mb": round(float(bytes_uploaded_mb), 2),
                    "session_minutes": round(float(session_minutes), 1),
                    "off_hours_actions": int(off_hours_actions),
                    "privilege_events": int(privilege_events),
                    "countries_count": int(countries_count),
                    "new_device": int(new_device),
                    "privileged_user": int(p["privileged_user"]),
                    "label": int(label) if include_labels else None,
                    "attack_type": attack_type,
                }
            )

    df = pd.DataFrame(rows)
    if missing_rate > 0:
        cols = ["failed_logins", "bytes_uploaded_mb", "session_minutes", "new_device"]
        mask = rng.random((len(df), len(cols))) < missing_rate
        for j, c in enumerate(cols):
            df.loc[mask[:, j], c] = np.nan
    return df

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="demo_data.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = generate_corporate_activity(seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"saved {args.output} with {len(df)} rows")

if __name__ == "__main__":
    main()
