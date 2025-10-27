import os
import pandas as pd
import joblib
from multidrgn import starfile
import argparse


def starfile_to_dataframe(starfile_path):
    s1 = starfile.Starfile.load(starfile_path)
    return s1.df, s1.headers


def assign_labels(n_rows, cutpoints, class_ids=None):
    labels = []
    start = 0
    if class_ids is not None and len(class_ids) != len(cutpoints):
        raise ValueError("# --labels must match number of classes defined by --class_boundaries.")
    for i, end in enumerate(cutpoints):
        seg_len = end - start
        lab = class_ids[i] if class_ids is not None else float(i)  
        labels.extend([lab] * seg_len)
        start = end
    return labels


def main(args):
    if args.merged_star and args.starfiles:
        raise ValueError("Provide either --merged_star or --starfiles.")

    # Merged star file as input
    if args.merged_star:
        df, headers = starfile_to_dataframe(args.merged_star)
        if not args.class_boundaries or not args.labels:
            raise ValueError("With --merged_star, provide BOTH --class_boundaries and --labels (one per class segment).")

        labels_list = assign_labels(len(df), args.class_boundaries, class_ids=[float(x) for x in args.labels])
        out_df = df
        out_headers = headers

    # Multiple star files as input
    elif args.starfiles:
        if not args.labels:
            raise ValueError("With --starfiles, provide --labels (one label per .star file).")
        if len(args.starfiles) != len(args.labels):
            raise ValueError("# --starfiles must match # --labels.")

        df_list = []
        headers_list = []
        labels_list = []
        for starfile_path, label in zip(args.starfiles, args.labels):
            df_i, headers_i = starfile_to_dataframe(starfile_path)
            df_list.append(df_i)
            headers_list.append(headers_i)
            labels_list.extend([float(label)] * len(df_i))  

        out_df = pd.concat(df_list, axis=0).reset_index(drop=True)
        out_headers = headers_list[0]

    else:
        raise ValueError("You must provide either --merged_star or --starfiles.")

    os.makedirs(args.outdir, exist_ok=True)

    merged_starfile_path = os.path.join(args.outdir, 'merged.star')
    merged_starfile = starfile.Starfile(out_headers, out_df)
    merged_starfile.write(merged_starfile_path)

    labels_path = os.path.join(args.outdir, 'labels.pkl')
    joblib.dump(labels_list, labels_path)

    print(f"Wrote: {merged_starfile_path}")
    print(f"Wrote: {labels_path}")



def add_args(parser):
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--merged_star", type=str, help="path to a single merged .star file")
    g.add_argument("--starfiles", nargs="+", type=str, help="list of .star files to merge")
    parser.add_argument("--outdir", required=True, type=str, help="output directory")

    parser.add_argument(
        "--class_boundaries",
        nargs="+",
        type=int,
        help="boundaries marking the end of each class (0-based index)"
             "e.g.,: --class_boundaries 1000 2000 3000")
    
    parser.add_argument(
        "--labels",
        nargs="+",
        help="in merge mode, # labels must match # classes in --class_boundaries"
             "otherwise, # labels must match # starfiles in --starfiles.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()
    main(args)