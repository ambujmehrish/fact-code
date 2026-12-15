#!/bin/bash
#SBATCH --job-name=fact-stage-a
#SBATCH --partition=boost_usr_prod
#SBATCH --account=CHANGE_ME
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1            # one torchrun; it spawns 4 workers
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/slurm/stage_a.sbatch"
