# Makefile for compiling monitor.cc and monitor.cu

# Compiler
CC = g++

# Compiler flags
CFLAGS = -Wall -Wextra -Wpedantic -std=c++11

# CUDA compiler
NVCC = nvcc

# CUDA compiler flags
NVCCFLAGS = -arch=sm_80 -G

# Object files
OBJS = monitor.o example.o

# Executable
EXEC = example

all: $(EXEC)

debug: NVCCFLAGS += -DDEBUG -g -G
debug: $(EXEC)

# Compile .cc files
monitor.o: monitor.cc
	$(CC) $(CFLAGS) -c monitor.cc -o monitor.o

# Compile .cu files
example.o: example.cu
	$(NVCC) $(NVCCFLAGS) -c example.cu -o example.o

# Link object files
$(EXEC): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $(EXEC) -lnvidia-ml -lpthread -lcudart

# Clean
clean:
	rm -f $(OBJS) $(EXEC)