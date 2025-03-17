import argparse
import pandas as pd
import pickle
from cryodrgn import starfile
import os
import joblib


def starfile_to_dataframe(starfile_path):
    s1 = starfile.Starfile.load(starfile_path)
    return s1.df, s1.headers


def main():
    parser = argparse.ArgumentParser(description="concatenate related star files and assign labels")
    parser.add_argument('--starfiles', type=str,  nargs='+', help="list of .star files")
    parser.add_argument('--labels', type=int,  nargs='+', help="list of labels (in same order as star files)")
    parser.add_argument('--outdir', type=str, required=True, help="output directory to save concat star file and labels.pkl")

    args = parser.parse_args()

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
    
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
            

    merged_starfile_path = os.path.join(args.outdir, 'merged.star')
    merged_starfile = starfile.Starfile(headers, concatenated_df)
    merged_starfile.write(merged_starfile_path)

    labels_path = os.path.join(args.outdir, 'labels.pkl')    
    joblib.dump(labels_list, labels_path)


if __name__ == "__main__":
    main()
