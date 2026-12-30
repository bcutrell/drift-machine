# Drift Machine

A small local LLM looks at made-up accounts, chooses trade, wait or ask a person, and shows its work. It never connects to a broker.

This is step 1: ten cards, a plain drift rule and one model decision per card. All of the data is made up. This is a demo, not investment advice.

## Run it

You need Python 3.10 or later. There is nothing else to install for the cards and the rule:

```sh
python3 -m drift_machine show 1
python3 -m drift_machine rule all
```

For the model, install [Ollama](https://ollama.com/download) 0.31.2 or later. Older versions [ignored the answer format](https://github.com/ollama/ollama/issues/14645) on Qwen3.5.

```sh
ollama pull qwen3.5:4b
python3 -m drift_machine decide 1
python3 -m drift_machine decide all
```

To try another size, pull it and name it, or set `DRIFT_MODEL`:

```sh
python3 -m drift_machine decide all --model qwen3.5:2b
```

## Compare model sizes

This runs all ten cards on each model and prints the decisions next to the drift rule, with the number that match the answer key and the median time per decision:

```sh
for size in 0.8b 2b 4b 9b; do ollama pull qwen3.5:$size; done
python3 -m drift_machine compare
```

Together the four [Qwen3.5 downloads](https://ollama.com/library/qwen3.5) take about 14 to 16 GB of disk. To compare others, name them: `compare qwen3.5:2b qwen3.5:4b`. A model you haven't pulled is left out. Loading time isn't counted.

## Accounts without a target

`target_percent` is optional for each account in `cards.json`. Without it, the program doesn't calculate drift or guess a target. It says "no target, not supported yet" and never sends the account to the model. All ten cards have a target.

## Answer the cards first

`answers.json` and `policy.txt` in `drift_machine/` hold draft answers and the draft policy behind them. Answer the cards before you open either file. While the key is a draft, `decide` keeps it hidden and `compare` shows only how many answers match, never which ones.

To lock the key, put the real answers in `answers.json`, change `policy.txt` to match, and set `status` to `final`. `decide` then shows the key and a score too.

## Test it

```sh
python3 -m unittest
```

The tests use a stand-in for Ollama, so they check the program, not the model.
