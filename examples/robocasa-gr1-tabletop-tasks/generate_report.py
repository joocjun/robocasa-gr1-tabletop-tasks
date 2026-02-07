import json
import os
import glob
import pandas as pd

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
        print("No results found.")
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing result JSON files")
    parser.add_argument("--output_file", type=str, default="eval_report.md", help="Path to save Markdown report")
    args = parser.parse_args()
    
    generate_report(args.results_dir, args.output_file)
