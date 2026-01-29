import csv
import sys

def calculate_avg_response_time_from_csv(csv_path: str) -> None:
    try:
        times = []
        skipped = 0
        total_rows = 0

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            if not reader.fieldnames:
                raise ValueError("CSV appears to have no header row.")

            if "response_time_sec" not in reader.fieldnames:
                raise ValueError(
                    f"Column 'response_time_sec' not found. Columns: {reader.fieldnames}"
                )

            for row in reader:
                total_rows += 1
                value = row.get("response_time_sec", "")

                if value is None or value.strip() == "":
                    skipped += 1
                    continue

                try:
                    times.append(float(value))
                except ValueError:
                    skipped += 1

        if not times:
            avg_time = 0.0
            min_time = 0.0
            max_time = 0.0
        else:
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)

        print(f"Total rows read: {total_rows}")
        print(f"Valid rows (response_time_sec): {len(times)}")
        print(f"Skipped rows: {skipped}")
        print(f"Average response time (sec): {avg_time:.4f}")
        print(f"Min response time (sec): {min_time:.4f}")
        print(f"Max response time (sec): {max_time:.4f}")

    except FileNotFoundError:
        print(f"File not found: {csv_path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage:\n"
            "  python 4.utils/calculate_time_from_csv.py <csv_path>\n"
            "Example:\n"
            "  python 4.utils/calculate_time_from_csv.py 5.results/gemma3_4b/bcdata/ki67_results.csv"
        )
        sys.exit(1)

    calculate_avg_response_time_from_csv(sys.argv[1])
