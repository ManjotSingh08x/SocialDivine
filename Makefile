.PHONY: test demo
test:
	python -m pytest
demo:
	python -m geoloc.demo --config config.yaml --output artifacts/demo

