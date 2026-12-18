"""Run one step of the project by name.

Usage: python main.py <command> [options]
Example: python main.py regression
         python main.py predict --set LeadTime=200
Run "python main.py" with no command to see the list of commands.
"""

import os
import subprocess
import sys

# Each command name and the script it runs
COMMANDS = {
    "prepare": "step1_prepare_data.py",
    "analyze": "step2_eda.py",
    "regression": "step3_regression.py",
    "classification": "step4_classification.py",
    "cluster": "step5_clustering.py",
    "pca-lda": "step6_pca_lda.py",
    "time-check": "step7_time_check.py",
    "evaluate": "step8_final_test.py",
    "all": "run_all.py",
    "predict": "predict.py",
    "app": "app.py",
}

# The folder of this file, so the scripts are found from any terminal folder
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))


# Print every command with the script it runs
def print_commands():
    print("Usage: python main.py <command>")
    print("Commands:")
    for name in COMMANDS:
        print("  " + name.ljust(16) + "-> " + COMMANDS[name])
    print("Options after 'predict' (for example --set Meal=BB) are passed to predict.py.")


# Build the command line: the app needs "streamlit run", the rest are plain Python scripts
def build_command(name, extra_options):
    script = COMMANDS[name]
    if name == "app":
        return [sys.executable, "-m", "streamlit", "run", script]
    return [sys.executable, script] + extra_options


def main():
    # No command, or a command we don't know: show the list and stop with code 1
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        if len(sys.argv) >= 2:
            print("Unknown command: " + sys.argv[1])
        print_commands()
        sys.exit(1)

    # Run the script with the same Python (the venv's) and pass on its exit code
    name = sys.argv[1]
    command = build_command(name, sys.argv[2:])
    finished = subprocess.run(command, cwd=PROJECT_FOLDER)
    sys.exit(finished.returncode)


if __name__ == "__main__":
    main()
