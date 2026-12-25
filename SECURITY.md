# Security

## Reporting a problem

If you find a security problem in Clarity Renderer, please report it privately: open the repo's **Security** tab and click **Report a vulnerability**. Only you and I can see the report.

Please include:

* What happens, and the steps to make it happen.
* The version you ran (for example, 1.0.0), and your graphics card and driver version.
* The file that causes it, if there is one.

I work on Clarity by myself, so I can't promise a response time, but I'll read every report. Please give me a chance to fix the problem before sharing it publicly.

## What counts

The most likely security problem is a file that makes Clarity read or write memory it shouldn't, such as a damaged or malicious cooked scene (`.vcscene`), glTF file, or texture.

For everything else, including wrong-looking images, slow frames, and crashes that don't involve a file from someone else, please open a normal [issue](https://github.com/Dilithium14/Clarity/issues).

## Supported versions

Only the [latest release](https://github.com/Dilithium14/Clarity/releases/latest) gets fixes.

A cooked scene works only with the release it came from. Only open scenes from people you trust.
