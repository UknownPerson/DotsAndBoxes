CXX ?= g++
CXXFLAGS ?= -O2
PYTHON ?= python3
TARGET := build/dots
ifeq ($(OS),Windows_NT)
TARGET := build/dots.exe
LDFLAGS += -static
PYTHON := python
endif
HEADERS := $(wildcard src/*/*.hpp src/*/*/*.hpp third_party/*/*.hpp weights/*.hpp)

.PHONY: all test
all: $(TARGET)

$(TARGET): src/main.cpp $(HEADERS)
	$(PYTHON) -c "from pathlib import Path; Path('build').mkdir(exist_ok=True)"
	$(CXX) -std=gnu++17 $(CPPFLAGS) $(CXXFLAGS) -mpopcnt -pthread $< -o $@ $(LDFLAGS)

test: $(TARGET)
	$(PYTHON) -m unittest discover -s tests -v
