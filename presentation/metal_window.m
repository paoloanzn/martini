#import "presentation/metal_window.h"

#import <QuartzCore/CATransaction.h>

NSWindow* create_metal_window(id<MTLDevice> device, CGSize size) {
    NSApplication* app = NSApplication.sharedApplication;
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    [app finishLaunching];
    NSWindow* window =
        [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, size.width, size.height)
                                    styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                              NSWindowStyleMaskMiniaturizable
                                      backing:NSBackingStoreBuffered
                                        defer:NO];
    window.releasedWhenClosed = NO;
    window.title = @"Martini — Metal validation";
    NSView* view = window.contentView;
    view.wantsLayer = YES;
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.device = device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    // The guest already encodes SDR pixels. Tag them for display conversion
    // without applying the sRGB transfer function again on Metal writes.
    CGColorSpaceRef colors = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (colors) {
        layer.colorspace = colors;
        CGColorSpaceRelease(colors);
    }
    layer.frame = view.bounds;
    layer.drawableSize = size;
    layer.displaySyncEnabled = YES;
    layer.maximumDrawableCount = 3;
    layer.framebufferOnly = NO;
    [view.layer addSublayer:layer];
    [window center];
    [window makeKeyAndOrderFront:nil];
    [app activate];
    [window displayIfNeeded];
    [CATransaction flush];
    return window;
}

bool pump_window(NSWindow* window) {
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, true);
    NSEvent* event;
    while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                       untilDate:NSDate.distantPast
                                          inMode:NSDefaultRunLoopMode
                                         dequeue:YES])) {
        [NSApp sendEvent:event];
    }
    [NSApp updateWindows];
    [CATransaction flush];
    return window.visible;
}
