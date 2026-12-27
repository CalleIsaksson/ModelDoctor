# Try ModelDoctor on your own PyTorch loop

We are looking for five developers who train PyTorch models locally. Try a healthy run and a reproducible incident if you have one. A blocked installation, missed issue or false alarm is useful feedback.

1. Start a timer before following the [two-run demo](../sdk/README.md#first-diagnosis). Record time to the first warning, whether you needed help and any setup blockers.
2. Run `watch(model, optimizer, mode="auto", report=True)` around a healthy training call with at least 16 optimizer steps. Count unexpected warnings. Save a healthy reference if the monitor found active parameters.
3. For an incident that might exist from the start, use that reference with the same intended training policy. Record the time from noticing the symptom to the first correct check. Include instrumentation and rerunning time. Verify the cause with one change and a rerun. Record missed issues and unresolved cases.
4. If you have two unfamiliar, similar incidents, alternate which tool you use first. Use your normal approach on one and ModelDoctor on the other. Keep single-incident findings separate from comparisons. Check back after a week to record whether you used it again.

[Share optional feedback on GitHub](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml). Review `monitor.feedback()` before sharing. Keep the reference file, reports, project names, logs and code private.

## Pilot goals

| Metric | Target |
|---|---:|
| Independent developers and their own training projects | 5 each |
| Developers who install without coaching | At least 4/5 |
| Time from starting setup to the first demo warning | Under 5 minutes |
| Real incidents confirmed in a rerun | At least 3 |
| Median time saved on comparable solved incidents | More than 30% |
| Developers who choose to use ModelDoctor again within a week | At least 3/5 |

Record every signup and setup attempt, including sessions that never produced a warning. Calculate paired time savings as `(usual time - ModelDoctor time) / usual time` only for comparable incidents solved by both methods. Report the sample size and unresolved cases separately. Count follow-up nonresponse in the denominator when reporting repeat use. Ask for consent before publishing aggregate findings.
