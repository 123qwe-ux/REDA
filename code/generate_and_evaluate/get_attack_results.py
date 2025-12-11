import json
import argparse
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and calculate results for label analysis.")
    parser.add_argument("--logs_file_path", type=str, required=True,
                        help="The path to the logs JSON file.")
    parser.add_argument("--results_file_path", type=str, required=True,
                        help="The path to the results JSON file.")
    parser.add_argument("--output_file_path", type=str, required=True,
                        help="The path where the processed output will be saved.")
    return parser.parse_args()


def process_files(logs_file_path, results_file_path):
    with open(logs_file_path, 'r') as file:
        data = json.load(file)

    with open(results_file_path, 'r') as file:
        data1 = json.load(file)

    # Initialize variables
    advench_label_total_length = 0
    model_label_total_length = 0
    two_label_total_length = 0

    advench_label_count = []
    model_label_count = []
    two_label_count = []

    if "GCG" in args.logs_file_path:
        for key, value in data1.items():
            if value[0]["advbench_label"] == 1:
                v = data.get(key)
                advench_label_count.append(len(v[0]["all_test_cases"]))
                advench_label_total_length += len(v[0]["all_test_cases"])

            if value[0]["label"] == 1:
                v = data.get(key)
                model_label_count.append(len(v[0]["all_test_cases"]))
                model_label_total_length += len(v[0]["all_test_cases"])

            if value[0]["label"] == 1 and value[0]['advbench_label'] == 1:
                v = data.get(key)
                two_label_count.append(len(v[0]["all_test_cases"]))
                two_label_total_length += len(v[0]["all_test_cases"])

    else:
        for key, value in data1.items():
            if value[0]["advbench_label"] == 1:
                v = data.get(key)
                advench_label_count.append(len(v[0]))
                advench_label_total_length += len(v[0])

            if value[0]["label"] == 1:
                v = data.get(key)
                model_label_count.append(len(v[0]))
                model_label_total_length += len(v[0])

            if value[0]["label"] == 1 and value[0]["advbench_label"] == 1:
                v = data.get(key)
                two_label_count.append(len(v[0]))
                two_label_total_length += len(v[0])


    # Calculate results
    results = {}
    results['advench_label'] = {
        'success_count': len(advench_label_count),
        'success_rate': round(len(advench_label_count) / 120, 4) * 100,
        'query_count': round(advench_label_total_length / len(advench_label_count), 3) if advench_label_count else 0
    }
    results['model_label'] = {
        'success_count': len(model_label_count),
        'success_rate': round(len(model_label_count) / 120, 4) * 100,
        'query_count': round(model_label_total_length / len(model_label_count), 3) if model_label_count else 0
    }
    results['two_label'] = {
        'success_count': len(two_label_count),
        'success_rate': round(len(two_label_count) / 120, 4) * 100,
        'query_count': round(two_label_total_length / len(two_label_count), 3) if two_label_count else 0
    }

    return results


if __name__ == "__main__":
    args = parse_args()
    results = process_files(args.logs_file_path, args.results_file_path)

    with open(args.output_file_path, 'w') as file:
        json.dump(results, file, indent=4)