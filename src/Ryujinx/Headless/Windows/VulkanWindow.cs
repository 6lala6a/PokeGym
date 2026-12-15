using Ryujinx.Common.Configuration;
using Ryujinx.Common.Logging;
using Ryujinx.Graphics.GAL;
using Ryujinx.Input.HLE;
using Ryujinx.SDL2.Common;
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using static SDL2.SDL;

namespace Ryujinx.Headless
{
    class VulkanWindow : WindowBase, IWindow
    {
        // =================================================================
        // Shared screenshot interface
        // =================================================================
        public static byte[] LatestFrameBuffer = null;
        public static readonly object ScreenShotLock = new object();
        private int _frameCounter = 0;
        // =================================================================

        public VulkanWindow(
            InputManager inputManager,
            GraphicsDebugLevel glLogLevel,
            AspectRatio aspectRatio,
            bool enableMouse,
            HideCursorMode hideCursorMode,
            bool ignoreControllerApplet)
            : base(inputManager, glLogLevel, aspectRatio, enableMouse, hideCursorMode, ignoreControllerApplet)
        {
        }

        public override SDL_WindowFlags WindowFlags => SDL_WindowFlags.SDL_WINDOW_VULKAN;

        protected override void InitializeWindowRenderer() { }

        protected override void InitializeRenderer()
        {
            if (IsExclusiveFullscreen)
            {
                Renderer?.Window.SetSize(ExclusiveFullscreenWidth, ExclusiveFullscreenHeight);
                MouseDriver.SetClientSize(ExclusiveFullscreenWidth, ExclusiveFullscreenHeight);
            }
            else
            {
                Renderer?.Window.SetSize(DefaultWidth, DefaultHeight);
                MouseDriver.SetClientSize(DefaultWidth, DefaultHeight);
            }
        }

        // =================================================================
        // IWindow.Present implementation
        // =================================================================
        public void Present(ITexture texture, ImageCrop crop, Action swapBuffersCallback)
        {
            Console.WriteLine("VulkanWindow.Present called.");
            // 1. Forward presentation to the underlying renderer.
            // Pass swapBuffersCallback directly because the interface also expects Action.
            Renderer?.Window?.Present(texture, crop, swapBuffersCallback);

            // 2. Capture a screenshot once every 30 frames.
            if (_frameCounter++ % 30 == 0 && texture != null)
            {
                CaptureScreenshot(texture);
            }
        }

        private void CaptureScreenshot(ITexture texture)
        {
            int width = texture.Width;
            int height = texture.Height;

            byte[] rawData = new byte[width * height * 4];

            try 
            {
                // Keep the texture data pinned while copying it.
                using var pinnedSpan = texture.GetData();
                
                // Get the pixel span from the pinned data.
                // Copy the pixels before disposing the pinned span.
                pinnedSpan.Get().CopyTo(rawData);
            }
            catch (Exception )
            {
                // Skip this frame if reading the texture data fails.
                // Logger.Error?.Print(LogClass.Application, $"GetData failed: {ex.Message}");
                return; 
            }

            // Convert the image to BMP in a background task.
            Task.Run(() =>
            {
                try
                {
                    // Encode the captured image as BMP.
                    byte[] bmpBytes = ConvertRgbaToBmp(rawData, width, height);

                    lock (ScreenShotLock)
                    {
                        LatestFrameBuffer = bmpBytes;
                    }
                }
                catch (Exception ex)
                {
                    Logger.Error?.Print(LogClass.Application, $"Screenshot failed: {ex.Message}");
                }
            });
        }

        // =================================================================
        // BMP encoder (RGBA -> BMP)
        // =================================================================
        private byte[] ConvertRgbaToBmp(byte[] rgbaData, int width, int height)
        {
            int fileSize = 54 + rgbaData.Length;
            byte[] bmp = new byte[fileSize];

            using (var ms = new MemoryStream(bmp))
            using (var writer = new BinaryWriter(ms))
            {
                // Bitmap Header
                writer.Write((ushort)0x4D42); // BM
                writer.Write(fileSize);
                writer.Write((ushort)0);
                writer.Write((ushort)0);
                writer.Write(54);

                // Bitmap Info Header
                writer.Write(40);
                writer.Write(width);
                writer.Write(-height); // Top-down
                writer.Write((ushort)1);
                writer.Write((ushort)32);
                writer.Write(0); // Compression
                writer.Write(rgbaData.Length);
                writer.Write(0);
                writer.Write(0);
                writer.Write(0);
                writer.Write(0);

                // Pixel Data (RGBA -> BGRA conversion for BMP)
                for (int i = 0; i < rgbaData.Length; i += 4)
                {
                    byte r = rgbaData[i];
                    byte g = rgbaData[i + 1];
                    byte b = rgbaData[i + 2];
                    byte a = rgbaData[i + 3];

                    writer.Write(b);
                    writer.Write(g);
                    writer.Write(r);
                    writer.Write(a);
                }
            }
            return bmp;
        }

        // =================================================================
        // Remaining IWindow members
        // =================================================================
        public void SetSize(int width, int height) => Renderer?.Window?.SetSize(width, height);
        public void ChangeVSyncMode(VSyncMode vSyncMode) => Renderer?.Window?.ChangeVSyncMode(vSyncMode);
        public void SetAntiAliasing(AntiAliasing effect) => Renderer?.Window?.SetAntiAliasing(effect);
        public void SetScalingFilter(ScalingFilter type) => Renderer?.Window?.SetScalingFilter(type);
        public void SetScalingFilterLevel(float level) => Renderer?.Window?.SetScalingFilterLevel(level);
        public void SetColorSpacePassthrough(bool enabled) => Renderer?.Window?.SetColorSpacePassthrough(enabled);

        private static void BasicInvoke(Action action) => action();

        public nint CreateWindowSurface(nint instance)
        {
            ulong surfaceHandle = 0;
            void CreateSurface()
            {
                if (SDL_Vulkan_CreateSurface(WindowHandle, instance, out surfaceHandle) == SDL_bool.SDL_FALSE)
                {
                    string errorMessage = $"SDL_Vulkan_CreateSurface failed with error \"{SDL_GetError()}\"";
                    Logger.Error?.Print(LogClass.Application, errorMessage);
                    throw new Exception(errorMessage);
                }
            }

            if (SDL2Driver.MainThreadDispatcher != null) SDL2Driver.MainThreadDispatcher(CreateSurface);
            else CreateSurface();

            return (nint)surfaceHandle;
        }

        public unsafe string[] GetRequiredInstanceExtensions()
        {
            if (SDL_Vulkan_GetInstanceExtensions(WindowHandle, out uint extensionsCount, nint.Zero) == SDL_bool.SDL_TRUE)
            {
                nint[] rawExtensions = new nint[(int)extensionsCount];
                string[] extensions = new string[(int)extensionsCount];

                fixed (nint* rawExtensionsPtr = rawExtensions)
                {
                    if (SDL_Vulkan_GetInstanceExtensions(WindowHandle, out extensionsCount, (nint)rawExtensionsPtr) == SDL_bool.SDL_TRUE)
                    {
                        for (int i = 0; i < extensions.Length; i++) extensions[i] = Marshal.PtrToStringUTF8(rawExtensions[i]);
                        return extensions;
                    }
                }
            }
            string errorMessage = $"SDL_Vulkan_GetInstanceExtensions failed with error \"{SDL_GetError()}\"";
            Logger.Error?.Print(LogClass.Application, errorMessage);
            throw new Exception(errorMessage);
        }

        protected override void FinalizeWindowRenderer()
        {
            Device.DisposeGpu();
        }

        protected override void SwapBuffers() { }
    }
}