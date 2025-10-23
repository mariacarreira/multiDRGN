import os
import pandas as pd
import joblib
from multidrgn import starfile
import argparse

def starfile_to_dataframe(starfile_path):
    s1 = starfile.Starfile.load(starfile_path)
    return s1.df, s1.headers


def add_args(parser):
    parser.add_argument('--starfiles', type=str, nargs='+', help="List of .star files (use this or --merged_star)")
    parser.add_argument('--labels', type=float, nargs='+', help="List of labels (in the same order as classes of particles in .star)")
    parser.add_argument('--merged_star', type=str, help="Path to a merged .star file (use this or --starfiles)")
    parser.add_argument('--class_boundaries_file', type=str, help="Path to a text file with class boundaries")
    parser.add_argument('--outdir', type=str, required=True, help="Output directory to save merged .star and labels.pkl")

def assign_labels_from_boundaries(df, boundaries):
    labels = []
    for i, (start, end) in enumerate(boundaries):
        labels.extend([i] * (end - start))
    if len(labels) != len(df):
        raise ValueError("Mismatch between total number of labels and rows in the dataframe.")
    return labels

def main(args):
    if args.merged_star and args.starfiles:
        raise ValueError("Provide either --merged_star or --starfiles.")

    if args.merged_star:
        df, headers = starfile_to_dataframe(args.merged_star)

        if args.class_boundaries_file:
            with open(args.class_boundaries_file, 'r') as f:
                boundaries = [list(map(int, line.split())) for line in f.readlines()]
            labels_list = assign_labels_from_boundaries(df, boundaries)
        elif args.labels:
            if len(args.labels) != len(df):
                raise ValueError("Number of labels must match number of particles in the merged .star file.")
            labels_list = args.labels
        else:
            raise ValueError("For a merged star, provide either --class_boundaries_file or --labels.")

        concatenated_df = df

    elif args.starfiles:
        if len(args.starfiles) != len(args.labels):
            raise ValueError("The number of starfiles must match the number of labels.")

        df_list = []
        headers_list = []
        labels_list = []

        for starfile_path, label in zip(args.starfiles, args.labels):
            df, headers = starfile_to_dataframe(starfile_path)
            df_list.append(df)
            headers_list.append(headers)
            labels_list.extend([label] * len(df))

        concatenated_df = pd.concat(df_list, axis=0).reset_index(drop=True)
        headers = headers_list[0]

    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    merged_starfile_path = os.path.join(args.outdir, 'merged.star')
    merged_starfile = starfile.Starfile(headers, concatenated_df if args.starfiles else df)
    merged_starfile.write(merged_starfile_path)

    labels_path = os.path.join(args.outdir, 'labels.pkl')
    joblib.dump(labels_list, labels_path)
    print(f"Starfile and labels saved to {args.outdir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()
    main(args)
