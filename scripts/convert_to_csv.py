import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Convert the SentimentAZ Excel dataset to CSV.")
    parser.add_argument(
        "--input",
        default="SentimentLabeledCommentsTwoDomainsMerged.xlsx",
        help="Path to the input .xlsx file.",
    )
    parser.add_argument(
        "--output",
        default="SentimentLabeledCommentsTwoDomainsMerged.csv",
        help="Path to the output .csv file.",
    )
    args = parser.parse_args()

    df = pd.read_excel(args.input, header=None, names=["comment", "label"])
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
