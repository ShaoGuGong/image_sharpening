IMAGE ?= assets/building.ppm
SIGMA ?= 3.0

SRCS := $(wildcard src/*.cu) $(wildcard src/*.rs)
BINARY := target/release/image_sharpening

all: $(BINARY)

$(BINARY): $(SRCS)
	cargo build -r

run: all
	./target/release/image_sharpening $(IMAGE) $(dir $(IMAGE)) -s $(SIGMA) -u

clean:
	cargo clean

.PHONY: all run clean
