.PHONY: install test run quick report clean

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -q

quick:        ## ~20 s smoke test, writes nothing
	wmlf run --quick

run:          ## full study, ~4 min on 2 cores; writes reports/
	wmlf run

report:       ## re-render reports/ from the cached run
	wmlf report

clean:
	rm -rf reports/run_cache.pkl .pytest_cache src/*.egg-info
