PYTHON ?= python3
OUT_DIR ?= site/data
SHARDS ?= 64
PAUSE ?= 0.5
MAX_PAGES ?= 0
TOKEN_FILE ?= _ref/cv.token

.PHONY: build-data clean

build-data:
	$(PYTHON) src/mirror/build_mirror.py --out-dir $(OUT_DIR) --shards $(SHARDS) --pause $(PAUSE) --max-pages $(MAX_PAGES) --token-file $(TOKEN_FILE)

clean:
	rm -rf site/data
