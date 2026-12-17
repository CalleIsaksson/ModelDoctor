# Try ModelDoctor on a PyTorch problem

We are looking for developers with a training loop that stopped improving unexpectedly. Try the tool on your own machine. Keep code, data and logs private. An unsuccessful attempt is useful too.

1. Start a timer before following the [CPU setup](../README.md#run-the-cpu-demo). Record the first blocker, help needed and seconds until the example works. Stop here and report the blocker if setup fails.
2. Pick two unfamiliar problems of similar difficulty if available. Flip a coin for which method goes first. Use your normal tools on one and ModelDoctor on the other. With only one problem, report a single case. Never reuse a solved problem as a timed comparison.
3. Start each timer when you see the symptom. Include instrumentation and training time. For ModelDoctor, [wrap expected updates](../web/README.md#measure-optimizer-steps-in-pytorch) in a known working run and the suspect run. Match the data split, logged epochs and learning-rate schedule. Compare A and B on the local server.
4. Write down each code check and elapsed seconds as you go. Verify a fix by repeating the run with only that change. Report time to the first check the rerun confirmed, or mark the problem unresolved after 30 minutes. Include incorrect suggestions and abstentions.
5. Compare two known healthy runs. Record any alert. After a week, record whether you used the tool again on another problem and why.

[Report a redacted result on GitHub](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=optimizer-pilot.yml). Issues are public. Omit employer details, file paths and proprietary measurements.

## How results will be read

Report individual cases, method order, setup failures, unresolved cases and false alerts per healthy pair. Compare times only for matched unfamiliar cases solved by both methods. Track attempted and completed repeat use separately. Keep automated tests separate. Three participants can reveal usability problems but cannot establish a typical time saving.
