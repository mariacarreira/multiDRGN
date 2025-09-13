# multiDRGN

## Documentation

multiDRGN is an updated cryoDRGN framework [ref] to **jointly analyze related cryo-EM datasets**, namely time-resolved EM data. MultiDRGN was developed with the goal of improving the interpretation of the latent space while also improving the resolution of the resulting volume ensembles. To achieve so, we directly incorporate information about the perturbation into the analysis process in the form of labels passed on to the encoder network.

For more detailed information on the original cryoDRGN framework, we refer the reader to 

multiDRGN was primarily tested on benchmark datasets of strutural heterogeneity published here [ref]. We are in the processing of testing multiDRGN in other datasets. If you have any that you would like us to train multiDRGN on, feel free to reach out at mariacar@mit.edu.


# add image 


## Installation 

```bash
conda create --name multidrgn python=3.9
conda activate multidrng
pip install multidrgn
pip install .
```

## Usage

The most significant changes relative to the cryoDRGN framework are in `train_vae`, which now has per-particle labels as input, in addition to particle images. 

```bash
cryodrgn train_vae particles.mrcs --poses pose.pkl --ctf ctf.pkl --zdim 8 -n 50 --labels label.pkl -o results 
```

##References 

XX

## License 

GPLv3


