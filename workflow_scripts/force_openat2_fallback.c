// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <sys/syscall.h>

long syscall(long number, ...) {
  // Return before reading arguments: openat2 is called with only four.
  if (number == SYS_openat2) {
    errno = ENOSYS;
    return -1;
  }
  // Forward the maximum of six arguments, as the C library does.
  va_list args;
  va_start(args, number);
  unsigned long a1 = va_arg(args, unsigned long);
  unsigned long a2 = va_arg(args, unsigned long);
  unsigned long a3 = va_arg(args, unsigned long);
  unsigned long a4 = va_arg(args, unsigned long);
  unsigned long a5 = va_arg(args, unsigned long);
  unsigned long a6 = va_arg(args, unsigned long);
  va_end(args);

  static long (*real_syscall)(long, ...) = 0;
  if (!real_syscall)
    real_syscall = dlsym(RTLD_NEXT, "syscall");
  return real_syscall(number, a1, a2, a3, a4, a5, a6);
}
