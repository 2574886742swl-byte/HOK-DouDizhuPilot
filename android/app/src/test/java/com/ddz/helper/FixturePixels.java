package com.ddz.helper;
import java.io.File;
// Android's unit test compile classpath omits java.desktop. Load ImageIO only on the host JVM.
public final class FixturePixels {
    public static int[] read(File f) throws Exception {
        Class<?> imageType = Class.forName("java.awt.image.BufferedImage");
        Object in = Class.forName("javax.imageio.ImageIO").getMethod("read",File.class).invoke(null,f);
        Object out = imageType.getConstructor(int.class,int.class,int.class).newInstance(1024,460,1);
        Object graphics = imageType.getMethod("createGraphics").invoke(out);
        Class<?> hints=Class.forName("java.awt.RenderingHints");
        Class.forName("java.awt.Graphics2D").getMethod("setRenderingHint",Class.forName("java.awt.RenderingHints$Key"),Object.class)
          .invoke(graphics,hints.getField("KEY_INTERPOLATION").get(null),hints.getField("VALUE_INTERPOLATION_BILINEAR").get(null));
        Class<?> g=Class.forName("java.awt.Graphics");
        g.getMethod("drawImage",Class.forName("java.awt.Image"),int.class,int.class,int.class,int.class,Class.forName("java.awt.image.ImageObserver"))
          .invoke(graphics,in,0,0,1024,460,null);
        g.getMethod("dispose").invoke(graphics);
        return (int[])imageType.getMethod("getRGB",int.class,int.class,int.class,int.class,int[].class,int.class,int.class)
          .invoke(out,0,0,1024,460,null,0,1024);
    }
}
