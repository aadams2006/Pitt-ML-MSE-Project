# Validation notes

The first manuscript test invocation exposed a test-fixture naming error: a path attribute named run shadowed unittest.TestCase.run. The fixture was renamed eval_run; no model, prediction or numerical artifact changed. Initial log is retained as manuscript_tests_initial.log. The final full publication-suite log is publication_tests.log.

Known historical hash failures are expected to remain visible. Stage 7 does not alter old test expectations or manifest hashes. The final structured summary distinguishes newly passing manuscript checks from historical failures.
