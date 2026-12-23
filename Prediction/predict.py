"""Predict with the saved models. No model is trained here.

Usage:
    python predict.py                      type the values of one customer
    python predict.py new_customers.csv    predict every row of a CSV file
"""
import sys
from pathlib import Path

import pandas as pd

from churn_utils import CATEGORIES, REQUIRED, clean, load_models, predict_all

MODELS = Path(__file__).resolve().parent.parent / "Models"


def ask_customer():
    print("Type the customer details (press Enter to take the value in [brackets]).\n")
    row = {}
    for col in REQUIRED:
        if col in CATEGORIES:
            options = CATEGORIES[col]
            menu = "  ".join(f"{i}={o}" for i, o in enumerate(options, 1))
            while True:
                answer = input(f"{col} ({menu}) [1]: ").strip() or "1"
                if answer.isdigit() and 1 <= int(answer) <= len(options):
                    row[col] = options[int(answer) - 1]
                    break
                print("  Please type one of the numbers shown.")
        else:
            low, high, default = (0, 72, 12) if col == "tenure" else (15, 150, 70)
            while True:
                answer = input(f"{col} ({low}-{high}) [{default}]: ").strip() or str(default)
                try:
                    if low <= float(answer) <= high:
                        row[col] = float(answer)
                        break
                except ValueError:
                    pass
                print(f"  Please type a number from {low} to {high}.")
    row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    return pd.DataFrame([row])


def main():
    try:
        models, prep = load_models(MODELS)
        if len(sys.argv) > 1:
            path = Path(sys.argv[1])
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            if path.suffix.lower() != ".csv":
                raise ValueError("Please give a .csv file.")
            raw = pd.read_csv(path)
            if raw.empty:
                raise ValueError("The file has no rows.")
        else:
            raw = ask_customer()
        data, _ = clean(raw)
        result = predict_all(data, models, prep)
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nStopped. No prediction made.")
    except (FileNotFoundError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        sys.exit(f"Error: {error}")

    print("\nRESULTS")
    for number, (_, line) in enumerate(result.head(20).iterrows(), 1):
        print(f"\nCustomer {number}")
        for name, value in line.items():
            print(f"  {name:32s} {value}")
    if len(result) > 20:
        out = Path("predictions.csv")
        result.to_csv(out, index=False)
        print(f"\n{len(result)} rows predicted. All results saved to {out.resolve()}")


if __name__ == "__main__":
    main()
