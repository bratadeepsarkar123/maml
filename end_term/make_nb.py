import json

def process_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Fix imports and plotting for notebook environment
    content = content.replace("matplotlib.use('Agg')\n", "")
    content = content.replace("plt.savefig(save_path, dpi=150, bbox_inches='tight')", "plt.show()\n    # plt.savefig(...)")
    
    # Split lines and retain newlines for JSON format
    return [line + '\n' for line in content.split('\n')]

cells = [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Meta-Learning for Wireless Channel Estimation 📡\n",
        "This notebook combines all phases of the project: Data Generation, Training, and Evaluation.\n",
        "**Make sure your runtime is using a GPU!** Go to `Runtime > Change runtime type` and set hardware accelerator to `T4 GPU`."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "!pip install torch numpy matplotlib"
      ],
      "outputs": [],
      "execution_count": None
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Phase 1: Data Generation\n",
        "Generates synthetic wireless channel tasks."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": process_file('generate_data.py'),
      "outputs": [],
      "execution_count": None
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Phase 2: Meta-Training (MAML & Reptile)\n",
        "Trains the models across the generated tasks."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": process_file('train.py'),
      "outputs": [],
      "execution_count": None
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Phase 3: Testing & Evaluation\n",
        "Evaluates the models on unseen test environments against a baseline."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": process_file('test.py'),
      "outputs": [],
      "execution_count": None
    }
]

notebook = {
  "cells": cells,
  "metadata": {
    "colab": {
        "name": "MAML_Wireless_Channel_Estimation.ipynb",
        "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 4
}

with open('MAML_Wireless_Channel_Estimation.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)
