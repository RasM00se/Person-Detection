# SNN for People Detection

## Setup
Preferably using the provided devcontainer, using vscode.
Change the `/data` mount to where your data is.

Otherwise look at `.devcontainer/postCreateCommand.sh` for hints on which packages you need.

## Dataset
The `Create_Dataset.ipynb` notebook shows how we can produce a 128x128 cropped version of PEDRo with both foreground and background samples.
A prepared version is saved in `datasets/speck-pedro-default`.
You need to download the PEDRo dataset from https://github.com/SSIGPRO/PEDRo-Event-Based-Dataset

## Examples
We prepared one example for training an ANN, and one for setting up and starting training an SNN.

## MLFlow
The SNN example shows how to use mlflow for logging metrics. To use simply run the training code, and in a terminal run `mlflow ui` and then open `localhost:5000` or `localhost:5001` in a browser.


