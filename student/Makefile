CXX ?= c++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude -DDATA_FILE=\"data/stories.txt\"
LDLIBS += -lm
SOURCES = src/main.cpp src/vocab.cpp src/bigram.cpp src/tinygpt.cpp

.PHONY: all clean test
all: tinygpt

tinygpt: $(SOURCES) include/tinygpt.h include/weights.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@ $(LDLIBS)

test_math: tests/test_math.cpp src/vocab.cpp src/tinygpt.cpp include/tinygpt.h include/weights.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_math.cpp src/vocab.cpp src/tinygpt.cpp -o $@ $(LDLIBS)

test: tinygpt test_math
	./test_math
	sh ../scripts/test_cli.sh ./tinygpt

clean:
	rm -f tinygpt test_math
