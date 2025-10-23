# multiDRGN

## Documentation

multiDRGN [ref] leverages the cryoDRGN framework (version 3.3.3) [ref] to **jointly reconstruct the heterogeneity in multiple related cryo-EM datasets**, namely time-resolved EM datasets. 

multiDRGN was developed with the goal of improving the interpretability of the latent space. To achieve so, we directly **incorporate information about the perturbation into the reconstruction process in the form of per-dataset labels** passed on to the encoder network, alongside the particle images.

multiDRGN was primarily tested on benchmark datasets of strutural heterogeneity [ref]. We are in the processing of testing multiDRGN in other datasets.

For any questions/suggestions, feel free to reach out at mariacar@mit.edu.


# add image 


## Installation 

```bash
conda create --name multidrgn python=3.9
conda activate multidrng
pip install multidrgn
pip install .
```

## Usage

The most significant changes relative to the cryoDRGN framework are in `gen_labels` and `train_vae`.

If your related datasets are in the form of individual star files (recommended), create labels as follows:

```bash
multidrgn gen_labels --starfiles dataset1.star dataset2.star --labels 0,1 --outdir labels_results
```

If you already have a merged star file with all datasets, run the command below. Class boundaries define the number of particles from each dataset (same order as labels) in the merged star file.

```bash
multidrgn gen_labels --merged_star merged.star --labels 0,1 --class_boundaries_file 50 100 --outdir labels_results
```

```bash
multidrgn train_vae particles.mrcs --poses pose.pkl --ctf ctf.pkl --zdim 8 -n 50 --labels labels_results/labels.pkl -o results 
```

Alternatively to run multidrgn `gen_labels`, a .pkl file with labels can be independently generated and provided to multidrgn `train_vae`.


All other cryodrgn commands are available in the multiDRGN framework in the form of e.g.

```bash
multidrgn downsample --args
```


##References 

XX

## License 

GPLv3


