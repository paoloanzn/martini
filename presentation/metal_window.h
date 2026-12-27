#pragma once
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

#ifdef __cplusplus
extern "C" {
#endif
NSWindow* create_metal_window(id<MTLDevice> device, CGSize size);
bool pump_window(NSWindow* window);
#ifdef __cplusplus
}
#endif
