# AJW-ResGAT code package

## Run
    pip install -r requirements.txt        # Python 3.12 was used
    python -m unittest tests -v
    ./run_all.sh nf-unsw-v2 NF-UNSW-NB15-v2.csv ACW
Datasets: nf-unsw-v2, nf-cicids2018-v2, nf-toniot-v1, darknet2020.
Single model:
`python run.py --dataset D --csv F --model ajw --acw ACW`
Run `splits.py` for the dataset first.

## Settings
Parameters are in config.json (command-line flags override the training
ones). Only the two-hop limit of 10 was checked against manuscript text.
The layer count (2) is fixed in the code.

## Files
config.json, config.py, acw.py, data.py, graph.py, model.py, baselines.py,
splits.py, run.py, bootstrap.py, report.py, tests.py, run_all.sh

## Partitions
Exact duplicate rows and self-loops are removed, then a stratified
subsample is taken (seed 42; UNSW 25%, CICIDS 3%, others 100%). Seeds 42-51.
- stratified: 10% development set for tuning; the rest split 70/15/15.
- disjoint: 10% of IPs form the development set; remaining IPs are split
  70/15/15 and crossing flows are dropped. It fails on DarkNet2020
  (empty partition, seed 44). One connected component holds 99.6% of
  DarkNet flows, so a component-based split is not viable either.

## Training and tuning
Features are fitted on training rows only. 20 random-search trials per
model, at most 200 epochs, patience 20; HGB uses 200 trees. All one-hop
flows are used, with at most 10 two-hop neighbours. E-Line-GAT samples up
to 10 adjacent flows at each end of a flow.



## Testing status
Unit tests pass. On real DarkNet2020 data, split creation and a 2-epoch
AJW-ResGAT trial were run (not a result). E-Line-GAT was tested only on
simulated data. Not yet tested: the three NF datasets, GPU, full tuning
budgets and run_all.sh as a whole. 