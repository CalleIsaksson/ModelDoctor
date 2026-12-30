# Try ModelDoctor on your own PyTorch loop

I'm looking for a couple of PyTorch developers to try ModelDoctor on a single CPU or CUDA GPU. If you have a training loop you already know, try ModelDoctor and tell me where it helps or gets in the way. A blocked install, a missed issue or a false alarm is useful feedback.

[Watch the 30-second demo](https://raw.githubusercontent.com/CalleIsaksson/ModelDoctor/main/docs/media/modeldoctor-live-demo.mp4) · [Install from GitHub and run it locally](../sdk/README.md#first-diagnosis)

1. Start a timer before following the two-run demo. Look for the warning at **step 3** naming `encoder.weight` and suggesting a check for `detach()`. Record time to the first warning, whether you needed help and any setup blockers.
2. Run `watch(model, optimizer, mode="auto", report=True)` around a healthy training call with at least 16 optimizer steps. Count unexpected warnings. Save a healthy reference if the monitor found active parameters.
3. For an incident that might exist from the start, use that reference with the same intended training policy. Record the time from noticing the symptom to the first correct check. Include instrumentation and rerunning time. Verify the cause with one change and a rerun. Record missed issues and unresolved cases.
4. If you have two unfamiliar, similar incidents, alternate which tool you use first. Use your normal approach on one and ModelDoctor on the other. Keep single-incident findings separate from comparisons. Check back after a week to record whether you used it again.

Reply to the pilot invitation or use the [GitHub feedback form](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml). Setup time, false alarms and what you tried are enough. Review `monitor.feedback()` before sharing. Keep the reference file, reports, project names, logs and code private.

## Overall pilot goals

These targets cover the whole pilot, including future invitations.

| Metric | Target |
|---|---:|
| Independent developers and their own training projects | 5 each |
| Developers who install without coaching | At least 4/5 |
| Time from starting setup to the first demo warning | Under 5 minutes |
| Real incidents confirmed in a rerun | At least 3 |
| Median time saved on comparable solved incidents | More than 30% |
| Developers who choose to use ModelDoctor again within a week | At least 3/5 |

Record every signup and setup attempt, including sessions that never produced a warning. Calculate paired time savings as `(usual time - ModelDoctor time) / usual time` only for comparable incidents solved by both methods. Report the sample size and unresolved cases separately. Count follow-up nonresponse in the denominator when reporting repeat use. Ask for consent before publishing aggregate findings.
