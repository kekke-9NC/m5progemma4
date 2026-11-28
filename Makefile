CXX = xcrun --sdk macosx clang++
CXXFLAGS = -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter
OBJCXXFLAGS = $(CXXFLAGS) -fobjc-arc
LDFLAGS = -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework AudioToolbox

TARGET = m5gemma4
SRCS = src/tokenizer.cpp src/safetensors.mm src/engine.mm src/media.mm src/roofline.mm src/main.mm

all: $(TARGET)

.PHONY: all clean test check-deps

test: $(TARGET)
	./$(TARGET) --bench

check-deps: $(TARGET)
	otool -L $(TARGET)

$(TARGET): $(SRCS) src/json_mini.hpp src/tokenizer.hpp src/safetensors.hpp src/engine.hpp src/media.hpp src/roofline.hpp src/gemma4_kernels.metal
	$(CXX) $(OBJCXXFLAGS) -x objective-c++ src/safetensors.mm -c -o build_safetensors.o
	$(CXX) $(OBJCXXFLAGS) -x objective-c++ src/engine.mm -c -o build_engine.o
	$(CXX) $(OBJCXXFLAGS) -x objective-c++ src/media.mm -c -o build_media.o
	$(CXX) $(OBJCXXFLAGS) -x objective-c++ src/roofline.mm -c -o build_roofline.o
	$(CXX) $(OBJCXXFLAGS) -x objective-c++ src/main.mm -c -o build_main.o
	$(CXX) $(CXXFLAGS) -c src/tokenizer.cpp -o build_tokenizer.o
	$(CXX) build_tokenizer.o build_safetensors.o build_engine.o build_media.o build_roofline.o build_main.o $(LDFLAGS) -o $(TARGET)
	rm -f build_*.o

clean:
	rm -f $(TARGET) build_*.o
