# The coding task tests: how to run them

60 small C++ changes, each through several files. Your card writes the answers; we build and test them on our side.
`task_gen` writes the tasks, `task_run` asks a running server and saves each answer as a text file. **Neither program
builds or runs any code the model wrote**, and no compiler is needed. The tasks are generated:
nothing of yours is in them.

Use a release that has both programs in `bin` (2026.12.14.02 or newer), and run the commands in its folder. From
the release after 2026.12.18.03 on, they come in the release's kit (`inferzero-<version>-kit-win64.zip` or
`-kit-linux-x64.tar.gz`): unpack it over the release's folder first.

**1. Write the tasks** (a second or two, the same files on every computer):

```powershell
.\bin\task_gen.exe --out tasks --seeds 1-20
```

On Linux: `./bin/task_gen --out tasks --seeds 1-20`

**2. Start the server** in a window of its own, with the model the request names and no other client connected:

```powershell
.\bin\serverz.exe -m C:\models\model.gguf --port 8080 --no-prefix-cache
```

On Linux: `./bin/serverz -m /models/model.gguf --port 8080 --no-prefix-cache`

Add `--mode fast`, `--mtp` or a switch only where the request says so.

**3. Ask the tasks** in a second window:

```powershell
.\bin\task_run.exe tasks answers-precise --port 8080
```

On Linux: `./bin/task_run tasks answers-precise --port 8080`

After five tasks it prints how long the rest will take. You can stop it at any time: started again with the same
folders, it goes on with the tasks that have no answer yet. Use a new answers folder for every model, mode or card.

**4. Send the answers:** zip the answers folder and attach it to the issue, with

- the card, the system and the driver version;
- the release, the model's file name and the exact server command;
- the last lines `task_run` printed, and anything unusual on the way (a restart of the server, for example).

The files hold the server's replies as they came, with their speeds. Please send them all, the strange ones too: an
answer that breaks off or repeats itself is part of the result.

How the tasks are made and scored: [design-task-tests.md](https://github.com/rizagp/inferzero/blob/main/docs/design-task-tests.md).
