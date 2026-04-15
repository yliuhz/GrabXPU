CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall
LDFLAGS  ?= -lxpurt -lpthread

# If your XRE SDK is not on the default search path, set XPU_SDK_ROOT:
#   make XPU_SDK_ROOT=/path/to/xre-sdk
ifdef XPU_SDK_ROOT
CXXFLAGS += -I$(XPU_SDK_ROOT)/include
LDFLAGS  += -L$(XPU_SDK_ROOT)/lib -Wl,-rpath,$(XPU_SDK_ROOT)/lib
endif

TARGET = gg

.PHONY: all clean

all: $(TARGET)

$(TARGET): gg.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)
