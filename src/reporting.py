# src/reporting.py

import os
import csv
from collections import Counter
from datetime import datetime

def generate_summary_report(log, video_path):
    """Calculates statistics from the threat log and saves to a CSV file."""
    if not log:
        print("No data logged; skipping report generation.")
        return "analysis_summary.csv"

    report_path = video_path if isinstance(video_path, str) else f"Webcam Session ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
    total_frames = len(log)
    counts = Counter(log)
    levels = ["NO THREAT", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    summary = {level: f"{(counts.get(level, 0) / total_frames) * 100:.2f}" for level in levels}
    
    highest_level_index = 0
    for i, level in enumerate(levels):
        if counts.get(level, 0) > 0:
            highest_level_index = i
    summary['highest_threat_level'] = levels[highest_level_index]

    report_data = {
        'video_path': os.path.basename(report_path),
        'total_frames': total_frames,
        'no_threat_percent': summary['NO THREAT'],
        'low_threat_percent': summary['LOW'],
        'medium_threat_percent': summary['MEDIUM'],
        'high_threat_percent': summary['HIGH'],
        'critical_threat_percent': summary['CRITICAL'],
        'highest_threat_level': summary['highest_threat_level'],
        'analysis_timestamp': datetime.now().isoformat()
    }

    csv_file = 'analysis_summary.csv'
    file_exists = os.path.isfile(csv_file)
    try:
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=report_data.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(report_data)
        print(f"Analysis summary for '{report_path}' saved to '{csv_file}'")
    except IOError as e:
        print(f"Error writing to CSV file: {e}")

    return csv_file