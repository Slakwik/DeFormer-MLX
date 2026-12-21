import AppKit
let im = NSImage(size:NSSize(width:1024,height:1024))
im.lockFocus()
let path = NSBezierPath(roundedRect:NSRect(x:65,y:65,width:894,height:894),xRadius:205,yRadius:205)
NSGradient(starting:NSColor(srgbRed:0.065,green:0.08,blue:0.18,alpha:1),ending:NSColor(srgbRed:0.14,green:0.21,blue:0.31,alpha:1))!.draw(in:path,angle:55)
for (i,h) in [144,318,528,248,435,340,122].enumerated() {
let rect = NSRect(x:209+i*90,y:512-h/2,width:66,height:h)
NSGradient(starting:.systemTeal,ending:NSColor(srgbRed:0.38,green:1,blue:0.75,alpha:1))!.draw(in:NSBezierPath(roundedRect:rect,xRadius:33,yRadius:33),angle:90)
}
im.unlockFocus()
try! NSBitmapImageRep(data:im.tiffRepresentation!)!.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:"icon.png"))
