import json
import os
import glob


def generate_report(results_dir, output_file):
    json_files = glob.glob(os.path.join(results_dir, "*.json"))
    data = []

    for file in json_files:
        with open(file, "r") as f:
            try:
                res = json.load(f)
                data.append(res)
            except json.JSONDecodeError:
                print(f"Error reading {file}")

    if not data:
        print(f"No results found in {results_dir}.")
        return

    # Sort data by task name
    data.sort(key=lambda x: x["task"])

    # Create table rows
    markdown_table = "| Task | Success rate |\n| ---- | ------------ |\n"
    total_success = 0

    for entry in data:
        success_rate = entry["success_rate"] * 100
        markdown_table += f"| `{entry['task']}` | {success_rate:.1f}% |\n"
        total_success += success_rate

    # Calculate average
    avg_success = total_success / len(data) if data else 0
    markdown_table += f"| **Average** | {avg_success:.1f}% |\n"

    # Add header
    report_content = "# RoboCasa GR1 Tabletop Tasks evaluation benchmark result\n\n" + markdown_table

    with open(output_file, "w") as f:
        f.write(report_content)

    print(f"Report generated at {output_file}")


NUM_EXPECTED_TASKS = 24


def backfill_reports(top_level_dir):
    """Scan subdirectories for completed runs missing eval_report.md and generate them."""
    generated = 0
    skipped = 0
    incomplete = 0
    for entry in sorted(os.listdir(top_level_dir)):
        run_dir = os.path.join(top_level_dir, entry)
        if not os.path.isdir(run_dir):
            continue

        report_path = os.path.join(run_dir, "eval_report.md")
        if os.path.exists(report_path):
            skipped += 1
            continue

        json_files = glob.glob(os.path.join(run_dir, "*.json"))
        if len(json_files) < NUM_EXPECTED_TASKS:
            if json_files:
                print(f"Skipping {entry} ({len(json_files)}/{NUM_EXPECTED_TASKS} tasks, possibly still running)")
            incomplete += 1
            continue

        print(f"Generating report for {entry} ({len(json_files)} JSON files)...")
        generate_report(run_dir, report_path)
        generated += 1

    print(f"\nDone. Generated {generated} reports, skipped {skipped} (already had reports), {incomplete} incomplete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing result JSON files")
    parser.add_argument("--output_file", type=str, default="eval_report.md", help="Path to save Markdown report")
    parser.add_argument("--backfill", action="store_true", help="Scan results_dir for subdirectories missing eval_report.md and generate them")
    args = parser.parse_args()

    if args.backfill:
        backfill_reports(args.results_dir)
    else:
        generate_report(args.results_dir, args.output_file)
