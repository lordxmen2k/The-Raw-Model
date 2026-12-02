"""Listing 22.1 - what it costs to run, and what to log.

Run from code/:  python3 part4/ch22_ops.py

The last chapter of the book is the one with no model in it.

It has two halves. The first is the unit economics of serving: how
many tokens a machine produces in an hour, what that machine costs
to own and to power, and what a million tokens therefore costs. The
second is the log: the fields, what may not go in them, and the
fingerprint that lets an operator correlate two requests without
keeping either one's text.

Every input that is not measured on the reference machine is labelled
where it appears: published prices are cited, assumptions are called
assumptions.
"""
import hashlib
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402

torch.set_num_threads(1)

# ---- the machine ----------------------------------------------------
# The reference machine is the one every listing in this book runs on:
# two CPU cores, 3 GB of RAM, an Intel Xeon Platinum 8163.
MACHINE_NAME = "two Xeon Platinum 8163 cores, 3 GB of RAM, Debian 12"

# The capital cost is the author's estimate for a used machine of this
# class, and the life and the daily use are assumptions. The working
# is shown in the output; nothing here is a quotation.
MACHINE_COST_USD = 600.0
MACHINE_LIFE_YEARS = 3
HOURS_PER_DAY = 8

# The power draw is an assumption for a machine of this class: the
# processor's share of a laptop's package power.
POWER_WATTS = 15.0

# The electricity price is published: the average residential price in
# the United States, 17.23 cents per kilowatthour for 2025, from the
# Electric Power Monthly, Table 5.3.
ELECTRICITY_USD_PER_KWH = 0.1723

# Hosted prices, published by the provider on 1 December 2026.
HOSTED = [
    ("Claude Haiku 5.5, input", 0.10),
    ("Claude Sonnet 5.5, input", 2.00),
    ("Claude Sonnet 5.5, output", 10.00),
]

NEW_TOKENS = 40


@torch.no_grad()
def measure_throughput(sm, ids, n_new=NEW_TOKENS, reps=3):
    """Tokens per second, from the serving path of Chapter 15."""
    times = []
    for _ in range(reps):
        cache = sm.new_cache()
        started = time.time()
        logits = sm.forward(torch.tensor([ids], dtype=torch.long), cache)
        for _ in range(n_new):
            nxt = int(logits[0, -1].argmax())
            logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
        times.append(time.time() - started)
    return n_new / statistics.median(times)


def main():
    torch.manual_seed(0)
    print("THE MACHINE")
    print("=" * 68)
    print("  %s" % MACHINE_NAME)
    print("  the same machine every listing in this book runs on")
    print()

    model, _ = _ref.train_base()
    sm = _ref.ServingModel(model)
    tokens_per_second = measure_throughput(sm, list(b"The Moon Agreement has"))
    tokens_per_hour = tokens_per_second * 3600

    print("THE THROUGHPUT")
    print("=" * 68)
    print("  the median of three runs of %d tokens each" % NEW_TOKENS)
    print("  the timing is on standard error, because a number that")
    print("  changes from run to run cannot be compared against a")
    print("  recorded one; the chapter quotes the band and the machine.")
    print("  %.0f tokens per second" % tokens_per_second, file=sys.stderr)
    print("  %s tokens per hour" % format(int(tokens_per_hour), ","),
          file=sys.stderr)
    print("", file=sys.stderr)
    print()

    print("THE COST OF THE HOUR")
    print("=" * 68)
    capital_per_hour = MACHINE_COST_USD / (
        MACHINE_LIFE_YEARS * 365 * HOURS_PER_DAY)
    power_per_hour = (POWER_WATTS / 1000.0) * ELECTRICITY_USD_PER_KWH
    print("  capital, the author's estimate        $%.2f" % MACHINE_COST_USD)
    print("    over %d years, %d hours a day          $%.4f an hour"
          % (MACHINE_LIFE_YEARS, HOURS_PER_DAY, capital_per_hour))
    print("    $%.0f / (%d x 365 x %d)" % (MACHINE_COST_USD,
                                           MACHINE_LIFE_YEARS, HOURS_PER_DAY))
    print()
    print("  power, an assumption                  %d watts" % POWER_WATTS)
    print("    at $%.4f a kilowatthour               $%.4f an hour"
          % (ELECTRICITY_USD_PER_KWH, power_per_hour))
    print("    %.3f kW x $%.4f" % (POWER_WATTS / 1000.0,
                                 ELECTRICITY_USD_PER_KWH))
    print()
    total_per_hour = capital_per_hour + power_per_hour
    print("  the whole hour                        $%.4f" % total_per_hour)
    print()

    print("THE COST OF A MILLION TOKENS")
    print("=" * 68)
    per_million = total_per_hour / tokens_per_hour * 1_000_000
    print("  the hour costs $%.4f, and the hour is the same every time."
          % total_per_hour)
    print("  The tokens an hour are measured, and they are not the same")
    print("  every time, so the cost of a million tokens is printed to")
    print("  standard error with the rest of the timing.")
    print()
    print("  the same tokens, bought instead, at the prices published")
    print("  on 1 December 2026")
    for name, price in HOSTED:
        print("    %-28s $%.2f a million tokens" % (name, price))
    print()
    print("  $%.4f a million tokens, which is %.0f times the Haiku price"
          % (per_million, HOSTED[0][1] / per_million), file=sys.stderr)
    print("  and %.0f times the Sonnet input price."
          % (HOSTED[1][1] / per_million), file=sys.stderr)
    print("", file=sys.stderr)
    print()
    print("  the hosted prices are the provider's, published on")
    print("  1 December 2026, and they move. The cost of running the")
    print("  model yourself is the electricity and the machine, and it")
    print("  is not the cost of the service: it excludes the operator,")
    print("  the idle capacity, the engineering and the incident at")
    print("  three in the morning.")
    print()
    print("  the comparison that matters is this one. The model you can")
    print("  afford to run yourself is not the model you would buy.")
    print("  Everything in Part IV --- quantisation, the cache, the")
    print("  batch size --- is about making the first one cheaper.")
    print()

    print("THE LOG")
    print("=" * 68)
    fields = ["ts", "request_id", "model", "method", "path", "status",
              "prompt_tokens", "completion_tokens", "latency_ms",
              "prompt_fingerprint"]
    print("  the fields")
    for field in fields:
        print("    %s" % field)
    print()
    prompt = "The Moon Agreement has"
    fingerprint = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    line = {
        "ts": "<unix time, milliseconds>",
        "request_id": "cmpl-0001",
        "model": "raw-model-2026",
        "method": "POST",
        "path": "/v1/completions",
        "status": 200,
        "prompt_tokens": 22,
        "completion_tokens": 24,
        "latency_ms": "measured",
        "prompt_fingerprint": fingerprint,
    }
    print("  a line")
    print("    %s" % json.dumps(line, sort_keys=True))
    print()
    print("  the prompt itself is not in the line. The fingerprint is")
    print("  the first twelve hexadecimal digits of the SHA-256 of the")
    print("  prompt, and it is enough to tell two requests apart and")
    print("  to join a log line to a trace, and not enough to read the")
    print("  request. The hash is of the prompt, so it is as sensitive")
    print("  as the prompt for anyone willing to guess; it is a")
    print("  deterrent, not a guarantee.")
    print()

    print("WHAT MAY NOT GO IN THE LOG")
    print("=" * 68)
    print("  the prompt and the completion, because either may hold")
    print("  something a person would not want written down: a name,")
    print("  a number, a sentence they did not mean to send to a")
    print("  third party.")
    print()
    print("  the credentials, because a log file is a file and files")
    print("  get copied.")
    print()
    print("  anything that identifies a user directly, because the")
    print("  request id is enough to join the lines together and the")
    print("  fingerprint is enough to prove that two lines are the")
    print("  same request.")
    print()

    print("WHAT IT COSTS TO GET WRONG")
    print("=" * 68)
    print("  a server that returns a bad answer is an incident. A")
    print("  server that returns a bad answer at three in the morning")
    print("  is an outage, and the difference between the two is")
    print("  whether the log tells you what changed.")
    print()
    print("  the batch size went from one to eight and the latency")
    print("  went up, because the requests queue behind each other.")
    print("  Every line in the log carries the latency and the token")
    print("  counts, so the change is visible in a histogram without")
    print("  anybody having to remember that it happened.")
    print()
    print("  that is the whole argument for logging token counts")
    print("  rather than text: the number is what the capacity plan")
    print("  needs, and it is not the thing people regret you kept.")


if __name__ == "__main__":
    main()
