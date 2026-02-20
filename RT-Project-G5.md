
___
محمد جعفری پور ۴۰۱۱۰۵۷۹۷
امیرحسین میردادیان ۴۰۱۱۰۶۶۰۶

___

### گزارش پایانی پروژه



## مقدمه و بیان مسئله
در این پروژه، معماری زمانبندی وظایف برای محیط‌های اینترنت اشیاء (IoT) مجهز به سرورهای لبه (Edge Servers) پیاده‌سازی شده است. سیستم دارای دو دسته وظیفه است:
- **وظایف سخت (Hard Periodic):** در فاز آفلاین با رویکرد EDF بر روی خود دستگاه زمانبندی شده‌اند تا گارانتی اجرایی داشته باشند.
- **وظایف نرم (Soft Aperiodic):** به صورت تصادفی در فاز آنلاین وارد سیستم می‌شوند. برای پردازش این وظایف از پهنای باند باقیمانده‌ی دستگاه (رویکرد ITBS) استفاده می‌شود و در صورت کمبود منابع، به سرورهای لبه بارسپاری (Offloading) می‌شوند. تصمیم‌گیری در خصوص بارسپاری توسط الگوریتم یادگیری تقویتی (RL) صورت می‌گیرد تا سود سیستم (QoS) افزایش و زمان تکمیل (Makespan) کاهش یابد.

دو روش پایه (Baseline) برای مقایسه با روش پیشنهادی در نظر گرفته شده است: روش صرفاً محلی (Pure ITBS) و روش تصمیم‌گیرنده مبتنی بر الگوریتم ژنتیک (GA).

---


## تشریح خط‌به‌خط کدهای پیاده‌سازی شده (بخش مدل‌سازی و تولید داده)


### ۱. وارد کردن کتابخانه‌ها و تنظیمات اولیه (Imports & Settings)
در ابتدای کد، کتابخانه‌های مورد نیاز برای مدیریت داده‌ها، محاسبات ریاضی، رسم نمودارها و پیاده‌سازی یادگیری تقویتی فراخوانی شده‌اند:

- **`numpy` و `random`**: برای تولید اعداد تصادفی، توزیع‌های آماری (مثل توزیع نمایی) و عملیات ریاضی.
- **`pandas`**: برای ذخیره‌سازی نتایج شبیه‌سازی در قالب جداول (DataFrames) و استخراج فایل‌های CSV.
- **`seaborn` و `matplotlib`**: جهت رسم نمودارهای تحلیلی و مقایسه‌ای کیفیت خدمات، Makespan و ... .
- **`heapq`**: پیاده‌سازی صف اولویت‌دار (Priority Queue) که برای شبیه‌ساز زمانبندی (مثل EDF) به شدت حیاتی است.
- **`torch`, `nn`, `optim`**: ماژول‌های کتابخانه PyTorch برای ساخت، آموزش و بهینه‌سازی شبکه‌های عصبی در الگوریتم یادگیری تقویتی (RL).
- **`sns.set_theme`**: تنظیمات بصری پیش‌فرض کتابخانه Seaborn را برای تولید نمودارهای باکیفیت و مناسب برای گزارش‌های علمی اعمال می‌کند.

---

### ۲. تعریف کلاس‌های مدل (Class Definitions)

#### کلاس `HardTask` (وظایف متناوب سخت)
این کلاس ویژگی‌های وظایف سخت را مدل‌سازی می‌کند که باید در فاز آفلاین زمانبندی شوند:
- **`task_id`**: شناسه منحصربه‌فرد وظیفه.
- **`execution_time`**: زمان اجرای وظیفه ($C$).
- **`period`**: دوره تناوب وظیفه ($T$).
- **`deadline`**: مهلت زمانی که در این پروژه برابر با دوره تناوب فرض شده است ($D=T$).
- **`utilization`**: میزان بهره‌وری یا مصرف پردازنده که از تقسیم زمان اجرا بر تناوب ($U = C/T$) به دست می‌آید.

#### کلاس `SoftTask` (وظایف نامتناوب نرم)
این کلاس نشان‌دهنده وظایفی است که به صورت تصادفی در فاز آنلاین وارد سیستم می‌شوند:
- **`arrival_time`**: زمان ورود وظیفه به سیستم.
- **`deadline_relative`**: مهلت زمانی نسبی (فرصت مجاز برای اجرا پس از ورود).
- **`absolute_deadline`**: مهلت زمانی مطلق که مجموع زمان ورود و مهلت نسبی است.
- **`origin_device`**: شناسه دستگاه اینترنت اشیائی که این وظیفه را تولید کرده است (جهت بازگرداندن نتیجه پس از بارسپاری).

#### کلاس `IoTDevice` (دستگاه‌های اینترنت اشیاء)
این کلاس هر گره در محیط IoT را مدل می‌کند:
- در متد `__init__`، لیست وظایف، بهره‌وری وظایف سخت (`u_hard`) و بهره‌وری تخصیص یافته به سرور ITBS (`u_server`) مقداردهی اولیه می‌شوند.
- **متد `assign_hard_tasks`**: لیست وظایف سخت را دریافت کرده و مجموع بهره‌وری آن‌ها را محاسبه می‌کند. سپس پهنای باند سرور ITBS را با فرمول $U_{server} = 1 - U_{hard}$ محاسبه می‌کند (حداقل ۰.۰۱ تا از خطای تقسیم بر صفر جلوگیری شود).
- **بررسی زمانبندپذیری**: ابتدا بررسی تئوری ($U \le 1$) انجام می‌شود. سپس با فراخوانی تابع `generate_offline_edf_schedule` (شبیه‌ساز آفلاین)، امکان اجرای عملی آن‌ها بررسی شده و لاگ زمانبندی آفلاین ذخیره می‌گردد تا گارانتی صددرصدی اجرای وظایف سخت فراهم شود.
- **متد `assign_soft_tasks`**: وظایف نامتناوب تولید شده را به دستگاه اختصاص می‌دهد.

#### کلاس `EdgeServer` (سرورهای لبه)
- **`speed_factor`**: نشان‌دهنده ناهمگنی (Heterogeneity) سرورهای لبه است. سرورهای مختلف ضریب سرعت متفاوتی دارند که بر زمان پردازش وظایف بارسپاری‌شده تأثیر می‌گذارد (زمان اجرا بر این ضریب تقسیم می‌شود).

---

### ۳. توابع تولید داده و سناریوها (Data and Scenario Generators)

#### تابع `uunifast`
این تابع پیاده‌سازی الگوریتم معروف **UUniFast** است که در مقالات سیستم‌های بی‌درنگ (Real-Time Systems) کاربرد فراوان دارد.
- **هدف**: تقسیم یک بهره‌وری کلی (`u_total`) بین $n$ وظیفه به گونه‌ای که توزیع به‌صورت یکنواخت (Uniform) باشد.
- **نحوه کار**: با استفاده از یک حلقه و عملگرهای ریاضی تصادفی، سهم بهره‌وری هر وظیفه را تولید کرده و در لیستی به نام `utilizations` برمی‌گرداند. این کار از ایجاد وظایفی با بهره‌وری‌های غیرمنطقی جلوگیری می‌کند.

#### تابع `generate_scenario`
این تابع قلب تولید داده‌های شبیه‌سازی است و محیط سیستم اعم از دستگاه‌ها، سرورها و وظایف را برای یک سناریوی مشخص (مثلاً ۱۰۰ دستگاه و ۵ سرور) آماده می‌کند:
1. **تولید سرورهای لبه**: حلقه `for i in range(num_edge)` سرورهایی با ضریب سرعت تصادفی بین ۱.۵ تا ۴.۰ ایجاد می‌کند.
2. **تولید دستگاه‌های IoT و وظایف سخت**:
   - برای هر دستگاه، یک حلقه `while not valid_hard_tasks` وجود دارد. این حلقه به این دلیل تعبیه شده است که سیستم *ملزم* است مجموعه وظایف سختی تولید کند که قطعاً زمانبندپذیر باشند.
   - بهره‌وری هدف (بین ۰.۴ تا ۰.۷۵) انتخاب شده و با `uunifast` بین ۲۰ وظیفه تقسیم می‌شود.
   - زمان اجرای وظیفه (`c`) بر اساس بهره‌وری و دوره تناوب (بین ۲۰ تا ۲۰۰) محاسبه می‌شود.
   - اگر شرط تئوری و عملی (توسط شبیه‌ساز EDF آفلاین در کلاس IoTDevice) برقرار باشد، وظایف سخت تأیید شده و حلقه پایان می‌یابد.
3. **تولید وظایف نرم (Aperiodic)**:
   - با استفاده از یک حلقه `while` تا رسیدن به زمان پایان شبیه‌سازی (`simulation_time`)، وظایف نامتناوب تولید می‌شوند.
   - **زمان ورود**: فاصله بین ورود وظایف (Inter-arrival time) با استفاده از **توزیع نمایی** (`np.random.exponential`) مدل شده است که استانداردترین روش برای شبیه‌سازی ورود رویدادهای تصادفی در شبکه‌ها است.
   - زمان اجرا (بین ۵ تا ۲۵ واحد) و مهلت زمانی نسبی (بین ۱.۵ تا ۵ برابر زمان اجرا) به‌صورت تصادفی اختصاص داده شده و وظیفه به دستگاه اضافه می‌شود.
4. در نهایت لیست کامل دستگاه‌ها و سرورهای لبه برای اجرای فاز آنلاین بازگردانده می‌شود.



--- 


###  متد سازنده (`__init__`)
این متد وظیفه دارد محیط شبیه‌سازی را آماده کند و تمامی وظایف تولید شده توسط دستگاه‌های مختلف را در یک ساختار یکپارچه جمع‌آوری نماید.

```python
class GlobalSimulator:
    def __init__(self, iot_devices, edge_servers, sim_time, comm_delay=5):
        self.iot_devices = {d.device_id: d for d in iot_devices}
        self.edge_servers = edge_servers
        self.sim_time = sim_time
        self.comm_delay = comm_delay
        self.all_soft_tasks = []

        index = 0
        for d in iot_devices:
            for t in d.soft_tasks_stream:
                self.all_soft_tasks.append((t, index))
                index += 1
```

**توضیحات:**
*   **ورودی‌ها:** لیست دستگاه‌های IoT، لیست سرورهای لبه، زمان کل شبیه‌سازی و تاخیر پیش‌فرض شبکه (comm_delay) را دریافت می‌کند.
*   **`self.iot_devices`:** دستگاه‌ها را در یک دیکشنری ذخیره می‌کند تا بتوان با استفاده از `device_id` سریعاً به آن‌ها دسترسی پیدا کرد.
*   **تجمیع وظایف:** یک حلقه دوگانه (Nested Loop) روی تمام دستگاه‌ها و تمام وظایف نرم آن‌ها اجرا می‌شود. هدف این است که تمام وظایف پراکنده در دستگاه‌های مختلف، در یک لیست واحد به نام `self.all_soft_tasks` ریخته شوند. این کار باعث می‌شود مدیریت تصمیم‌گیری برای هزاران وظیفه آسان‌تر شود. هر وظیفه همراه با یک اندیس عددی ذخیره می‌شود.

---


###  بخش اول: توزیع وظایف
این متد با دریافت دیکشنری تصمیمات (`decisions_dict`)، مشخص می‌کند هر وظیفه باید کجا پردازش شود.

```python
    def run(self, decisions_dict):
        results = []
        local_queues = {d_id: [] for d_id in self.iot_devices.keys()}
        edge_queues = {i: [] for i in range(len(self.edge_servers))}

        for task, _ in self.all_soft_tasks:
            decision = decisions_dict.get(task.task_id, -1)
            if decision == -1:
                local_queues[task.origin_device].append(task)
            else:
                edge_queues[decision].append(task)
```

**توضیحات:**
*   **آماده‌سازی صف‌ها:** ابتدا برای هر دستگاه IoT یک صف خالی (برای اجرای محلی) و برای هر سرور لبه نیز یک صف خالی (برای بارسپاری) ایجاد می‌شود.
*   **حلقه توزیع:** روی تمام وظایف سیستم (`all_soft_tasks`) حرکت می‌کند.
*   **بررسی تصمیم:** برای هر وظیفه، شناسه تصمیم را از دیکشنری می‌خواند.
    *   اگر تصمیم **1-** باشد: یعنی الگوریتم تصمیم گرفته وظیفه به صورت **محلی** اجرا شود. پس وظیفه به صف همان دستگاه سازنده (`origin_device`) اضافه می‌شود.
    *   اگر تصمیم عددی مثل **0, 1, ...** باشد: یعنی وظیفه باید به آن **سرور لبه** خاص بارسپاری (Offload) شود.


---

###  بخش دوم: شبیه‌سازی اجرای محلی (Local Execution)
در این بخش، پردازش وظایفی که قرار است روی خود دستگاه IoT انجام شوند، شبیه‌سازی می‌شود. مدل استفاده شده در اینجا **Total Bandwidth Server (TBS)** است.

```python
        max_soft_finish_time = 0.0

        for d_id, queue in local_queues.items():
            queue.sort(key=lambda x: x.arrival_time)
            dev = self.iot_devices[d_id]
            d_k_prev = 0.0

            for task in queue:
                virtual_start = max(task.arrival_time, d_k_prev)
                virtual_deadline = virtual_start + (task.execution_time / dev.u_server)
                d_k_prev = virtual_deadline

                finish_time = virtual_deadline
                max_soft_finish_time = max(max_soft_finish_time, finish_time)

                tardiness = max(0, finish_time - task.absolute_deadline)
                qos = 1.0 if tardiness <= 0 else max(0.0, 1.0 - (tardiness / task.deadline_relative))

                results.append({
                    "task_id": task.task_id, "device_id": task.origin_device, "decision": "Local (ITBS)",
                    "finish_time": finish_time, "tardiness": tardiness, "qos": qos,
                    "is_schedulable": tardiness <= 0, "is_offloaded": False
                })
```

**توضیحات:**
*   **مرتب‌سازی:** صف هر دستگاه بر اساس زمان ورود (`arrival_time`) مرتب می‌شود (سیاست FIFO).
*   **الگوریتم TBS:** چون پردازنده دستگاه مشغول اجرای وظایف سخت هم هست، تمام CPU در اختیار وظیفه نرم نیست. متغیر `dev.u_server` نشان‌دهنده کسری از CPU است که به سرور TBS اختصاص داده شده.
    *   **زمان شروع مجازی:** ماکسیمم زمان ورود وظیفه و مهلت زمانی وظیفه قبلی.
    *   **محاسبه زمان پایان (virtual_deadline):** زمان اجرا (`execution_time`) تقسیم بر بهره‌وری (`u_server`) می‌شود. این تقسیم باعث می‌شود زمان اجرا "کش بیاید" و اثر کند بودن پردازش اشتراکی مدل‌سازی شود.
*   **محاسبه متریک‌ها:**
    *   **Tardiness (تاخیر):** اگر زمان پایان بیشتر از مهلت مطلق (`absolute_deadline`) باشد، مقدار مثبت خواهد بود.
    *   **QoS (کیفیت سرویس):** عددی بین 0 و 1. اگر تاخیر صفر باشد، QoS برابر 1 است. با افزایش تاخیر، QoS کاهش می‌یابد.

---


### بخش سوم: شبیه‌سازی اجرای در لبه (Edge Execution)
این بخش پیچیده‌ترین قسمت کد است که صف‌بندی در شبکه و زمان‌بندی **EDF (زودترین مهلت زمانی)** را در سرورهای لبه پیاده‌سازی می‌کند.

```python
        for s_idx, queue in edge_queues.items():
            server = self.edge_servers[s_idx]
            for t in queue:
                t.edge_arrival = t.arrival_time + self.comm_delay

            queue.sort(key=lambda x: x.edge_arrival)
            time_cursor = 0.0
            ready_queue = []
            task_idx = 0

            while task_idx < len(queue) or ready_queue:
                while task_idx < len(queue) and queue[task_idx].edge_arrival <= time_cursor:
                    heapq.heappush(ready_queue,
                                   (queue[task_idx].absolute_deadline, id(queue[task_idx]), queue[task_idx]))
                    task_idx += 1

                if not ready_queue:
                    time_cursor = queue[task_idx].edge_arrival
                    continue

                _, _, current_task = heapq.heappop(ready_queue)
                exec_duration = current_task.execution_time / server.speed_factor
                finish_at_edge = time_cursor + exec_duration
                finish_time = finish_at_edge + self.comm_delay

                time_cursor = finish_at_edge
                max_soft_finish_time = max(max_soft_finish_time, finish_time)

                tardiness = max(0, finish_time - current_task.absolute_deadline)
                qos = 1.0 if tardiness <= 0 else max(0.0, 1.0 - (tardiness / current_task.deadline_relative))

                results.append({
                    "task_id": current_task.task_id, "device_id": current_task.origin_device,
                    "decision": f"Edge_{s_idx}",
                    "finish_time": finish_time, "tardiness": tardiness, "qos": qos,
                    "is_schedulable": tardiness <= 0, "is_offloaded": True
                })
```

**توضیحات:**
*   **اعمال تاخیر شبکه:** ابتدا به زمان ورود تمام وظایف، مقدار `comm_delay` (زمان سفر داده در شبکه) اضافه می‌شود تا زمان رسیدن به سرور (`edge_arrival`) به دست آید.
*   **شبیه‌سازی رخداد-گسسته:** از یک حلقه `while` استفاده شده که تا زمانی که وظیفه‌ای برای پردازش وجود دارد، اجرا می‌شود. متغیر `time_cursor` نقش ساعت سرور را بازی می‌کند.
*   **صف اولویت‌دار (Heap):**
    *   وظایفی که تا زمان فعلی (`time_cursor`) به سرور رسیده‌اند، وارد صف آماده (`ready_queue`) می‌شوند.
    *   از `heapq` استفاده شده تا همواره وظیفه‌ای که **کمترین مهلت زمانی (Deadline)** را دارد، در بالای صف قرار گیرد. این دقیقاً پیاده‌سازی الگوریتم **EDF** است.
*   **پردازش وظیفه:**
    *   وظیفه با بالاترین اولویت از صف برداشته می‌شود.
    *   **مدت اجرا:** زمان اجرای وظیفه تقسیم بر `server.speed_factor` می‌شود. این یعنی سرورهای قوی‌تر (ضریب سرعت بالاتر) وظایف را سریع‌تر تمام می‌کنند.
    *   **زمان پایان نهایی:** زمان پایان پردازش + زمان تاخیر برگشت شبکه (`comm_delay`).
*   **محاسبه متریک‌ها:** مشابه حالت محلی، تاخیر و QoS برای وظایف بارسپاری شده محاسبه و در لیست نتایج ذخیره می‌شود.



### ۵. بازگرداندن نتایج

```python
        system_makespan = max_soft_finish_time
        return results, system_makespan
```

**توضیحات:**
در پایان، متغیر `system_makespan` که نشان‌دهنده لحظه‌ای است که آخرین وظیفه در کل سیستم (چه محلی چه لبه) به اتمام رسیده، محاسبه می‌شود. تابع، لیست کامل نتایج جزئیات هر وظیفه و این زمان نهایی را باز می‌گرداند.


---



### **بخش چهارم: الگوریتم‌های پایه (Baseline Algorithms)**

این بخش شامل دو تابع مجزا است: یکی برای شبیه‌سازی حالت اجرای کاملاً محلی (ITBS) و دیگری برای یافتن تصمیمات بهینه با استفاده از الگوریتم ژنتیک (GA).

#### **1. الگوریتم پایه ITBS (اجرای تماماً محلی)**
این تابع ساده‌ترین سناریوی ممکن را پیاده‌سازی می‌کند که در آن هیچ‌گونه بارسپاری (Offloading) به سرورهای لبه صورت نمی‌گیرد. هدف از این تابع، ایجاد یک معیار مبنا (Baseline) برای سنجش میزان بهبود حاصل از روش‌های هوشمند است.

```python
def run_baseline_itbs(simulator):
    decisions = {task.task_id: -1 for task, _ in simulator.all_soft_tasks}
    return simulator.run(decisions)
```

**توضیحات عملکرد:**
این تابع یک دیکشنری تصمیم‌گیری ایجاد می‌کند که در آن برای تمامی وظایف نرم موجود در سیستم (که از `simulator.all_soft_tasks` استخراج شده‌اند)، مقدار تصمیم برابر با `1-` تنظیم می‌شود. در قرارداد این پروژه، عدد `1-` به معنای اجرای وظیفه بر روی پردازنده محلی دستگاه IoT است. پس از تنظیم تصمیمات، متد `run` از شبیه‌ساز فراخوانی می‌شود تا این سناریو اجرا شده و نتایج آن (شامل تاخیر و QoS) بازگردانده شود.



#### **2. الگوریتم پایه ژنتیک (Genetic Algorithm)**
این تابع یک رویکرد فراابتکاری (Meta-heuristic) کلاسیک برای حل مسئله تخصیص منابع است. الگوریتم ژنتیک با تقلید از فرآیند تکامل طبیعی، سعی می‌کند ترکیبی از تصمیمات (اجرای محلی یا بارسپاری به سرور خاص) را پیدا کند که میانگین کیفیت سرویس (QoS) را بیشینه نماید.

```python
def run_baseline_ga(simulator, pop_size=20, generations=10):
    tasks_list = simulator.all_soft_tasks
    num_genes = len(tasks_list)
    if num_genes == 0:
        return [], 0
    num_servers = len(simulator.edge_servers)
    gene_options = [-1] + list(range(num_servers))

    population = [[random.choice(gene_options) for _ in range(num_genes)] for _ in range(pop_size)]

    def evaluate(chrom):
        decisions = {tasks_list[i][0].task_id: chrom[i] for i in range(num_genes)}
        results, _ = simulator.run(decisions)
        if not results:
             return 0
        return sum(r['qos'] for r in results) / len(results)

    for gen in range(generations):
        fitness_scores = [evaluate(chrom) for chrom in population]
        best_idx = np.argmax(fitness_scores)
        new_population = [population[best_idx].copy()]

        def tournament_selection():
            participants = random.sample(list(range(pop_size)), 3)
            best = max(participants, key=lambda idx: fitness_scores[idx])
            return population[best]

        while len(new_population) < pop_size:
            p1 = tournament_selection()
            p2 = tournament_selection()
            cut = random.randint(1, num_genes - 1)
            child = p1[:cut] + p2[cut:]
            for i in range(num_genes):
                if random.random() < 0.05:
                    child[i] = random.choice(gene_options)
            new_population.append(child)
        population = new_population

    fitness_scores = [evaluate(chrom) for chrom in population]
    best_idx = np.argmax(fitness_scores)
    best_chrom = population[best_idx]
    final_decisions = {tasks_list[i][0].task_id: best_chrom[i] for i in range(num_genes)}

    return simulator.run(final_decisions)
```

**توضیحات عملکرد:**
این الگوریتم شامل مراحل زیر است:

1.  **مقداردهی اولیه (Initialization):** ابتدا لیست تمام وظایف دریافت شده و تعداد ژن‌های هر کروموزوم برابر با تعداد وظایف تعیین می‌شود. فضای جستجو (`gene_options`) شامل `1-` (محلی) و اعداد `0` تا `N-1` (شناسه سرورهای لبه) است. جمعیت اولیه به صورت تصادفی با اندازه `pop_size` ایجاد می‌شود.
2.  **تابع برازش (Fitness Function):** تابع داخلی `evaluate` تعریف شده است که یک کروموزوم (لیست تصمیمات) را دریافت کرده، آن را به فرمت دیکشنری تبدیل می‌کند و با اجرای شبیه‌ساز، میانگین `QoS` کل سیستم را به عنوان امتیاز شایستگی آن کروموزوم بازمی‌گرداند.
3.  **حلقه تکامل (Evolution Loop):** الگوریتم برای تعداد مشخصی نسل (`generations`) تکرار می‌شود:
    *   **ارزیابی:** امتیاز شایستگی تمام افراد جمعیت محاسبه می‌شود.
    *   **نخبه‌گرایی (Elitism):** بهترین فرد نسل فعلی بدون تغییر به نسل بعد منتقل می‌شود تا بهترین راه‌حل گم نشود.
    *   **انتخاب (Selection):** از روش «انتخاب تورنمنت» استفاده می‌شود. در هر بار، سه فرد تصادفی انتخاب شده و بهترین آن‌ها به عنوان والد برگزیده می‌شود.
    *   **تقاطع (Crossover):** دو والد انتخاب شده و از یک نقطه برش تصادفی با هم ترکیب می‌شوند تا فرزند جدید ایجاد شود.
    *   **جهش (Mutation):** برای حفظ تنوع ژنتیکی و جلوگیری از گیر افتادن در بهینه‌های محلی، هر ژن فرزند با احتمال ۵٪ ممکن است به صورت تصادفی تغییر کند.
4.  **استخراج نتیجه نهایی:** پس از پایان حلقه‌ها، بهترین کروموزوم از آخرین نسل انتخاب شده، به دیکشنری تصمیمات نهایی تبدیل می‌شود و شبیه‌ساز یک‌بار دیگر با این تصمیمات اجرا می‌شود تا نتایج دقیق خروجی (لیست `results` و زمان `makespan`) تولید گردد.


---

### **بخش پنجم: تولید خروجی‌ها و گزارش‌های نهایی**

این بخش مسئول **تولید خروجی‌ها و گزارش‌های نهایی** پروژه است. پس از اینکه سناریوها تولید شدند و شبیه‌سازی‌ها انجام گرفتند، نیاز است که مشخصات دقیق وظایف (Task Specifications) و نمونه‌ای از زمانبندی آفلاین (برای اثبات صحت عملکرد EDF) در قالب فایل‌های اکسل (CSV) ذخیره شوند تا در گزارش نهایی یا تحلیل‌های بعدی مورد استفاده قرار گیرند.


#### تابع `export_tasks_and_schedules`

این تابع تمامی داده‌های مربوط به دستگاه‌های IoT و وظایفشان را دریافت کرده و دو فایل خروجی مهم تولید می‌کند.

##### ۱. ورودی و متغیرهای اولیه
```python
def export_tasks_and_schedules(iot_devices_map):
    all_tasks_data = []

    # متغیرهایی برای ذخیره لاگ زمانبندی فقط یک دستگاه نمونه
    sample_device_schedule = None
    sample_device_name = ""
```
*   **`iot_devices_map`**: دیکشنری ورودی که کلید آن نام سناریو و مقدار آن لیستی از شیء‌های `IoTDevice` است.
*   **`all_tasks_data`**: لیست خالی برای جمع‌آوری اطلاعات تمام وظایف (هم سخت و هم نرم) جهت ساخت جدول مشخصات.
*   **`sample_device_schedule`**: هدف این است که لاگ لحظه‌به‌لحظه (Tick-by-tick) زمانبندی آفلاین را برای **همه** دستگاه‌ها ذخیره نکنیم (چون حجم فایل بسیار زیاد می‌شود). این متغیر فقط لاگِ **اولین دستگاهی** که دارای لاگ باشد را به عنوان نمونه نگه می‌دارد.

##### ۲. حلقه‌های استخراج داده
```python
    for scenario_name, iot_devices in iot_devices_map.items():
        for dev in iot_devices:
            # بررسی و ذخیره نمونه لاگ زمانبندی آفلاین (فقط برای اولین دستگاه یافت شده)
            if sample_device_schedule is None and len(dev.offline_schedule_log) > 0:
                sample_device_schedule = dev.offline_schedule_log
                sample_device_name = dev.device_id
```
*   برنامه روی تمام سناریوها و تمام دستگاه‌های داخل هر سناریو حلقه می‌زند.
*   **شرط `if`:** اگر هنوز نمونه‌ای ذخیره نشده (`None`) و دستگاه فعلی دارای لاگ زمانبندی آفلاین است، آن لاگ را در `sample_device_schedule` کپی می‌کند و نام دستگاه را نگه می‌دارد. این فایل بعداً به عنوان سند اثبات اینکه "تضمین مهلت وظایف سخت رعایت شده است" استفاده می‌شود.

##### ۳. جمع‌آوری داده‌های وظایف سخت (Hard Tasks)
```python
            for h_task in dev.hard_tasks:
                all_tasks_data.append({
                    "Scenario": scenario_name, "Device_ID": dev.device_id, "Task_Type": "Hard Periodic",
                    "Task_ID": h_task.task_id, "Arrival_Time": "-", "Execution_Time": h_task.execution_time,
                    "Deadline": h_task.deadline, "Period": h_task.period, "Utilization": round(h_task.utilization, 3)
                })
```
*   برای هر وظیفه سخت در دستگاه، یک دیکشنری به لیست اصلی اضافه می‌شود.
*   اطلاعات شامل شناسه، زمان اجرا، مهلت (Deadline)، دوره تناوب (Period) و ضریب بهره‌وری است.
*   چون وظایف سخت متناوب هستند، `Arrival_Time` خاصی ندارند (در هر دوره تکرار می‌شوند)، پس با `-` پر می‌شود.

##### ۴. جمع‌آوری داده‌های وظایف نرم (Soft Tasks)
```python
            for s_task in dev.soft_tasks_stream:
                all_tasks_data.append({
                    "Scenario": scenario_name, "Device_ID": dev.device_id, "Task_Type": "Soft Aperiodic",
                    "Task_ID": s_task.task_id, "Arrival_Time": s_task.arrival_time,
                    "Execution_Time": s_task.execution_time,
                    "Deadline": s_task.absolute_deadline, "Period": "-", "Utilization": "-"
                })
```
*   مشابه وظایف سخت، اما برای وظایف نرم که به صورت جریانی (Stream) تولید شده‌اند.
*   نوع وظیفه `Soft Aperiodic` ثبت می‌شود.
*   چون این وظایف نامتناوب هستند، `Period` و `Utilization` ندارند (با `-` پر می‌شوند)، اما `Arrival_Time` دقیق دارند که ثبت می‌شود.

##### ۵. ذخیره‌سازی فایل مشخصات وظایف (Tasks_Specifications.csv)
```python
    # تبدیل لیست داده‌ها به DataFrame پانداز و ذخیره در فایل CSV
    pd.DataFrame(all_tasks_data).to_csv("Tasks_Specifications.csv", index=False, encoding='utf-8-sig')
    print("✅ Tasks specification table saved.")
```
*   از کتابخانه `pandas` برای تبدیل لیست دیکشنری‌ها به یک جدول منظم استفاده می‌شود.
*   فایل `Tasks_Specifications.csv` ساخته می‌شود که شامل تمام جزئیات وظایف تولید شده در شبیه‌سازی است.

##### ۶. ذخیره‌سازی فایل نمونه زمانبندی (Offline_Schedule_Sample.csv)
```python
    # ذخیره لاگ زمانبندی آفلاین نمونه (اگر موجود باشد)
    if sample_device_schedule:
        pd.DataFrame(sample_device_schedule).to_csv(f"Offline_Schedule_Sample_{sample_device_name}.csv", index=False)
        print(f"✅ Offline schedule proof log for {sample_device_name} has been generated.")
```
*   اگر در مراحل قبل لاگی پیدا شده باشد، آن را در یک فایل جداگانه با نام دستگاه (مثلاً `Offline_Schedule_Sample_Device_0.csv`) ذخیره می‌کند.
*   این فایل نشان می‌دهد در هر "تیک" زمانی، کدام وظیفه سخت اجرا شده و آیا مهلتی از دست رفته است یا خیر (که طبق الگوریتم EDF نباید از دست برود).

#### **خلاصه خروجی‌های این بخش:**

1.  **فایل `Tasks_Specifications.csv`:** جدولی جامع از تمام وظایف (سخت و نرم)، زمان‌های ورود، اجرا و مهلت‌ها. مناسب برای بررسی توزیع بار کاری.
2.  **فایل `Offline_Schedule_Sample_X.csv`:** یک فایل لاگ دقیق برای **یک** دستگاه نمونه که نشان می‌دهد زمانبندی آفلاین وظایف سخت چگونه انجام شده است.

‍‍
#### تابع `save_and_plot`

```python
def save_and_plot(all_results, all_iot_devices_map):

    df = pd.DataFrame(all_results)

  

    plt.figure(figsize=(10, 6))

    sns.barplot(x="Scenario", y="Avg_QoS", hue="Method", data=df, palette="viridis")

    plt.title("System Average Quality of Service (QoS) across Scenarios")

    plt.ylabel("Average QoS (0.0 to 1.0)")

    plt.ylim(0, 1.1)

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig("1_System_Avg_QoS.png", dpi=300)

    plt.close()
    .
    .
    .
```

این تابع که نامش `save_and_plot` است، وظیفه‌ی نهایی‌سازی و بصری‌سازی (Visualization) نتایج یک شبیه‌سازی در حوزه **اینترنت اشیا (IoT)** و **زمان‌بندی وظایف (Task Scheduling)** را بر عهده دارد. به‌طور کلی، این کد داده‌های خام را می‌گیرد و ۶ نمودار تحلیلی دقیق برای مقایسه روش‌های مختلف (مثل RL، GA و ITBS) در سناریوهای متفاوت تولید می‌کند.

### ۱. آماده‌سازی داده‌ها

کد ابتدا داده‌های ورودی را که  لیستی از دیکشنری‌ها هستند، به یک **Pandas DataFrame** تبدیل می‌کند تا کار با آن‌ها (فیلتر کردن و گروه‌بندی) آسان شود.

### ۲. شرح نمودارهای تولید شده

این تابع ۶ فایل تصویر با کیفیت بالا (300 DPI) ذخیره می‌کند:

- **نمودار ۱: میانگین کیفیت سرویس (Avg QoS)**
    
    - **نوع:** Bar Plot
        
    - **هدف:** نشان می‌دهد هر متد در هر سناریو به‌طور متوسط چقدر در ارائه خدمات (QoS) موفق بوده است. بازه آن بین ۰ تا ۱ تنظیم شده است.
        
- **نمودار ۲: توزیع QoS وظایف (Box Plot)**
    
    - **نوع:** Box Plot (جعبه‌ای)
        
    - **هدف:** برخلاف نمودار اول که فقط میانگین را نشان می‌داد، این نمودار پراکندگی، میانه و داده‌های پرت (Outliers) مربوط به کیفیت سرویس را نشان می‌دهد. این کار با استفاده از داده‌های خام (`RawData`) انجام می‌شود.
        
- **نمودار ۳: زمان اتمام عملیات (System Makespan)**
    
    - **نوع:** Bar Plot
        
    - **هدف:** مقایسه کل زمانی که طول می‌کشد تا تمام وظایف در سیستم تمام شوند. معمولاً در زمان‌بندی، Makespan کمتر نشان‌دهنده کارایی بالاتر است.
        
- **نمودار ۴: نرخ زمان‌بندی وظایف نرم (Soft Schedulability)**
    
    - **نوع:** Bar Plot
        
    - **هدف:** چند درصد از وظایفی که محدودیت زمانی سخت نداشتند (Soft Tasks)، با موفقیت در مهلت مقرر (Deadline) اجرا شده‌اند.
        
- **نمودار ۵: نرخ برون‌سپاری (Offload Ratio)**
    
    - **نوع:** Bar Plot
        
    - **هدف:** نشان می‌دهد چه درصدی از وظایف به جای اجرا در دستگاه محلی، به لبه (Edge) یا ابر (Cloud) فرستاده شده‌اند.
        
- **نمودار ۶: قابلیت زمان‌بندی وظایف سخت (Hard Schedulability)**
    
    - **نکته فنی:** این بخش کمی متفاوت است. کد ابتدا چک می‌کند که در هر دستگاه IoT، آیا وظایف سخت (Hard Tasks) طبق الگوریتم EDF به صورت آفلاین قابل زمان‌بندی هستند یا خیر. سپس برای اینکه ظاهر نمودار با بقیه هماهنگ باشد، این داده‌ها را برای تمام متدها تکرار می‌کند.


---

### **بخش ششم:  تضمین زمان‌بندی**


این تابع قلب تپنده بخش "تضمین زمان‌بندی" (Hard Real-Time Guarantee) در پروژه است. هدف آن شبیه‌سازی دقیق رفتار پردازنده برای وظایف سخت (Periodic) است تا اثبات کند که با الگوریتم EDF، هیچ مهلتی از دست نمی‌رود.

در ابتدای تابع، ساختارهای داده‌ای لازم برای شبیه‌سازی آماده می‌شوند.

```python
def generate_offline_edf_schedule(hard_tasks, sim_window=500):
    schedule_log = []
    ready_queue = []
    next_arrival = {t.task_id: 0 for t in hard_tasks}
    job_counters = {t.task_id: 1 for t in hard_tasks}
```

**توضیحات:**
*   **`hard_tasks`**: لیستی از وظایف سخت که باید زمان‌بندی شوند.
*   **`sim_window`**: طول زمان شبیه‌سازی (تعداد تیک‌ها).
*   **`schedule_log`**: لیستی خالی که قرار است تاریخچه لحظه‌به‌لحظه اجرا را ذخیره کند.
*   **`ready_queue`**: صف وظایف آماده اجرا. وظایفی که زمان ورودشان رسیده اما هنوز تمام نشده‌اند در اینجا قرار می‌گیرند.
*   **`next_arrival`**: یک دیکشنری که کلید آن شناسه وظیفه و مقدار آن زمان ورود **نمونه بعدی** آن وظیفه است. در ابتدا برای همه وظایف روی صفر تنظیم می‌شود (شروع همزمان).
*   **`job_counters`**: برای شماره‌گذاری نمونه‌های مختلف یک وظیفه (مثلاً نمونه اول J1، نمونه دوم J2) استفاده می‌شود.



#### حلقه اصلی شبیه‌سازی (Time Loop)

این حلقه زمان را به صورت گسسته (تیک‌به‌تیک) جلو می‌برد. در هر تیک، وضعیت سیستم بررسی و به‌روزرسانی می‌شود.

```python
    for current_time in range(sim_window):
```

**توضیحات:**
متغیر `current_time` از صفر تا انتهای پنجره شبیه‌سازی حرکت می‌کند. تمام تصمیمات زمان‌بندی در داخل این حلقه گرفته می‌شود.



#### گام ۱: بررسی ورود وظایف جدید (Task Arrival)

در این بخش بررسی می‌کنیم آیا زمان ورود نمونه جدیدی از وظایف متناوب فرا رسیده است یا خیر.

```python
        for t in hard_tasks:
            if current_time == next_arrival[t.task_id]:
                abs_deadline = current_time + t.period
                ready_queue.append({
                    'task_id': t.task_id,
                    'rem_time': t.execution_time,
                    'abs_deadline': abs_deadline,
                    'job_id': f"J{job_counters[t.task_id]}"
                })
                next_arrival[t.task_id] += t.period
                job_counters[t.task_id] += 1
```

**توضیحات:**
برای هر وظیفه سخت موجود در لیست، چک می‌شود که آیا `current_time` برابر با زمان ورود مورد انتظار (`next_arrival`) است.
اگر زمان ورود فرا رسیده باشد:
1.  **محاسبه مهلت مطلق:** مهلت پایان (Deadline) برابر است با زمان فعلی به اضافه دوره تناوب وظیفه. این پارامتر کلیدی برای الگوریتم EDF است.
2.  **افزودن به صف:** یک دیکشنری حاوی اطلاعات وظیفه (شناسه، زمان لازم برای اجرا یا `rem_time`، مهلت مطلق و شناسه نمونه) به `ready_queue` اضافه می‌شود.
3.  **بروزرسانی وضعیت:** زمان ورود بعدی با افزودن دوره تناوب به زمان فعلی محاسبه می‌شود و شمارنده نمونه وظیفه یک واحد افزایش می‌یابد.



#### گام ۲: بررسی ایمنی (Deadline Miss Check)

این بخش برای اطمینان از صحت سیستم است. اگر وظیفه‌ای در صف باشد که زمان حال از مهلتش گذشته باشد، یعنی زمان‌بندی شکست خورده است.

```python
        for job in ready_queue:
            if current_time >= job['abs_deadline'] and job['rem_time'] > 0:
                return False, []
```

**توضیحات:**
روی تمام وظایف موجود در صف گردش می‌کنیم. اگر برای هر وظیفه، زمان فعلی از `abs_deadline` عبور کرده باشد اما هنوز `rem_time` (زمان باقی‌مانده اجرا) بزرگتر از صفر باشد، یعنی مهلت از دست رفته است (Deadline Miss). در این صورت تابع بلافاصله `False` برمی‌گرداند.



#### گام ۳: منطق اصلی EDF و اجرا

اینجا جایی است که تصمیم‌گیری انجام می‌شود. طبق الگوریتم Earliest Deadline First، وظیفه‌ای که نزدیک‌ترین مهلت را دارد باید اجرا شود.

```python
        if ready_queue:
            ready_queue.sort(key=lambda x: x['abs_deadline'])
            executing_job = ready_queue[0]

            schedule_log.append({
                'Time': current_time,
                'Task_ID': executing_job['task_id'],
                'Job_ID': executing_job['job_id'],
                'Remaining_C': executing_job['rem_time'] - 1,
                'Abs_Deadline': executing_job['abs_deadline']
            })

            executing_job['rem_time'] -= 1

            if executing_job['rem_time'] == 0:
                ready_queue.pop(0)
```

**توضیحات:**
1.  **بررسی صف:** ابتدا چک می‌شود که آیا وظیفه‌ای در `ready_queue` وجود دارد یا خیر.
2.  **مرتب‌سازی (Sort):** لیست وظایف بر اساس کلید `abs_deadline` به صورت صعودی مرتب می‌شود. این خط تضمین می‌کند که وظیفه‌ای با کوچک‌ترین (نزدیک‌ترین) مهلت در ابتدای لیست (اندیس ۰) قرار گیرد.
3.  **انتخاب (Selection):** اولین عنصر لیست به عنوان وظیفه در حال اجرا (`executing_job`) انتخاب می‌شود.
    *   *نکته:* چون این مرتب‌سازی در هر تیک انجام می‌شود، اگر وظیفه‌ای جدید با مهلت نزدیک‌تر وارد شود، بلافاصله جایگزین وظیفه فعلی می‌شود (Preemption).
4.  **ثبت لاگ:** جزئیات اجرا در این لحظه (زمان، شناسه وظیفه، زمان باقی‌مانده پس از اجرا) در `schedule_log` ذخیره می‌شود.
5.  **اجرا:** از `rem_time` وظیفه یک واحد کم می‌شود (شبیه‌سازی اجرای پردازنده).
6.  **اتمام:** اگر زمان باقی‌مانده به صفر برسد، وظیفه کامل شده و از صف `ready_queue` حذف می‌شود (`pop(0)`).



#### گام ۴: مدیریت زمان بیکاری (Idle Time)

اگر هیچ وظیفه‌ای در صف نباشد، پردازنده بیکار می‌ماند.

```python
        else:
            schedule_log.append({
                'Time': current_time,
                'Task_ID': 'IDLE',
                'Job_ID': '-',
                'Remaining_C': 0,
                'Abs_Deadline': '-'
            })
```

**توضیحات:**
اگر `ready_queue` خالی باشد، یک رکورد با عنوان `IDLE` در لاگ ثبت می‌شود. این نشان می‌دهد که در این تیک زمانی، پردازنده ظرفیت خالی داشته است.



#### بازگشت نتیجه نهایی

پس از اتمام حلقه زمان، اگر هیچ خطایی رخ نداده باشد، نتیجه موفقیت‌آمیز برگردانده می‌شود.

```python
    return True, schedule_log
```

**توضیحات:**
تابع یک تاپل برمی‌گرداند: مقدار `True` نشان‌دهنده این است که تمام وظایف در تمام طول شبیه‌سازی بدون از دست دادن مهلت اجرا شده‌اند و `schedule_log` تاریخچه کامل این اجرا را در اختیار سیستم قرار می‌دهد.

---

### **بخش هفتم: الگوریتم یادگیری تقویتی**



#### **۱. کلاس `PolicyNet` (شبکه عصبی خط‌مشی)**

این کلاس در واقع مغز متفکر سیستم یادگیری تقویت‌پذیری (RL) شماست که از یک شبکه عصبی چندلایه (MLP) ساده تشکیل شده است. این شبکه ۷ ویژگی ورودی (مانند ویژگی‌های وظیفه و وضعیت سرورها) را دریافت کرده و پس از عبور دادن آن‌ها از لایه‌های خطی و توابع فعال‌ساز ReLU، در نهایت مقادیری موسوم به Logits را در خروجی تولید می‌کند که نشان‌دهنده تمایل مدل به انتخاب هر یک از اکشن‌ها (اجرای محلی یا ارسال به سرورهای مختلف) است. ساختار شبکه به گونه‌ای طراحی شده که با کاهش تدریجی تعداد نورون‌ها در لایه‌های میانی، ویژگی‌های استخراج شده را فشرده و برای تصمیم‌گیری نهایی آماده می‌کند.

``` python
# -----------------------
# Policy Network (small MLP)
# -----------------------
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PolicyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        logits = self.net(x)
        return logits  # we'll apply softmax outside when sampling

```



  


####  **تابع `build_task_state` (آماده‌ساز وضعیت)**  

این تابع یک بردار وضعیت (state vector) ۷‌بعدی برای هر تسک نرم می‌سازد که مقادیرش به‌طور ساده نرمال‌سازی شده‌اند تا آموزش پایدارتر باشد؛ مؤلفه‌ها شامل مدت اجرای نرمال‌شده، ضربِ نسبت‌ بهِ حداکثرِ مهلت، زمان ورود نسبی به پنجرهٔ شبیه‌سازی، بار سخت محلی (`u_hard`)، ظرفیتِ نرخ سرویس محلی (`u_server`)، میانگین سرعت سرورهای لبه نرمال‌شده، و یک جایگاه رزرو برای فیچر آینده هستند. ورودی‌ها آبجکت‌های مدل (`task`, `device_obj`) و اطلاعات سرورها و زمان شبیه‌سازی‌اند؛ خروجی آرایهٔ `numpy.float32` است که مستقیماً به عنوان ورودی شبکهٔ سیاست استفاده می‌شود. نکتهٔ مهم اینکه این بردار ساده نگه داشته شده تا ابعاد پایین و تفسیرپذیر باقی بماند؛ برای مسائل دقیق‌تر می‌توان ویژگی‌های زمان حقیقیِ صف، بار لحظه‌ای سرورها یا فاصله به deadline را افزود.



``` python
# -----------------------
# Helper: build state vector for a soft task
# -----------------------
def build_task_state(task, device_obj, edge_servers, sim_time):
    # simple normalization; adjust if you change ranges
    max_exec = 50.0
    max_dead_mult = 200.0
    max_arrival = sim_time
    avg_edge_speed = np.mean([s.speed_factor for s in edge_servers]) if edge_servers else 1.0

    s = np.array([
        min(task.execution_time / max_exec, 1.0),
        min(task.deadline_relative / max_dead_mult, 1.0),
        min(task.arrival_time / max_arrival, 1.0),
        min(device_obj.u_hard, 1.0),
        min(device_obj.u_server, 1.0),
        min(avg_edge_speed / 5.0, 1.0),  # assume speeds up to ~5
        0.0  # reserved for future features (e.g., queue length)
    ], dtype=np.float32)
    return s

```



#### **۳. تابع `rollout_episode` (اجرای یک دوره تصمیم‌گیری)**  

این تابع فرآیند تصمیم‌گیری متوالی برای تمامی وظایف نرم موجود در یک شبیه‌سازی را مدیریت می‌کند. در هر مرحله، وضعیت فعلی یک وظیفه ساخته شده و به شبکه عصبی داده می‌شود؛ سپس بر اساس خروجی شبکه و با استفاده از استراتژی $\epsilon$-Greedy (برای تعادل بین اکتشاف و بهره‌برداری)، یک اقدام (Action) انتخاب می‌شود که تعیین می‌کند وظیفه در محل اجرا شود یا به یکی از سرورهای لبه فرستاده شود. در نهایت، این تابع تمام تصمیمات اتخاذ شده، احتمالات وقوع آن‌ها (Log Probs) و سوابق آماری را برای استفاده در مرحله آموزش یا ارزیابی جمع‌آوری کرده و باز می‌گرداند.

``` python
# -----------------------
# Episode rollout (policy acts sequentially on tasks)
# -----------------------
def rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=0.0):
    """
    Returns:
      decisions_dict, log_probs_list, probs_record
    """
    tasks_list = simulator.all_soft_tasks  # list of (SoftTask, idx)
    decisions = {}
    log_probs = []
    probs_record = []

    input_dim = 7
    for (task, _) in tasks_list:
        dev = device_map[task.origin_device]
        state_vec = build_task_state(task, dev, simulator.edge_servers, sim_time)
        state_t = torch.from_numpy(state_vec).unsqueeze(0)  # shape [1, input_dim]
        logits = policy_net(state_t)  # shape [1, num_actions]

        # create distribution (batch of size 1)
        m = torch.distributions.Categorical(logits=logits)

        # get probabilities for potential logging (numpy)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().flatten()
        probs_record.append(probs)

        # choose action (epsilon-greedy)
        num_actions = logits.shape[-1]
        if epsilon > 0.0 and random.random() < epsilon:
            action = random.randrange(num_actions)
        else:
            # sample from the policy distribution
            action = int(m.sample().item())

        # compute log prob ALWAYS from the distribution, using a 1-D tensor for shape stability
        action_tensor = torch.tensor([action], dtype=torch.long, device=logits.device)
        logp = m.log_prob(action_tensor)  # returns shape [1]
        logp = logp.squeeze()  # make it a 0-D tensor (scalar), consistent

        # map action: 0 -> local (-1 for simulator), 1..N -> server index (action-1)
        if action == 0:
            decisions[task.task_id] = -1
        else:
            decisions[task.task_id] = action - 1

        log_probs.append(logp)

    return decisions, log_probs, probs_record
```




#### **۴. تابع `compute_episode_reward` (محاسبه پاداش)**  

این تابع نقش "مربی" را ایفا می‌کند و کیفیت تصمیمات گرفته شده در طول یک دوره را با یک عدد واحد به نام پاداش (Reward) می‌سنجد. فرمول محاسبه پاداش در این بخش به صورت زیر است:

$$Reward = \text{Avg\_QoS} - (\lambda_{off} \cdot \text{Offload\_Ratio}) - (\lambda_{mk} \cdot \text{Norm\_Makespan})$$

در اینجا سیستم به ازای افزایش کیفیت سرویس (QoS) پاداش مثبت می‌گیرد، اما به ازای افزایش نرخ برون‌سپاری (به دلیل هزینه پهنای باند) و افزایش زمان کل اتمام وظایف (Makespan)، جریمه می‌شود تا یاد بگیرد بهینه‌ترین حالت توازن را بین این پارامترها پیدا کند

این تابع قابل تنظیم با ضرایب `lambda_off` و `lambda_mk` است تا بتوان سیاست را به سمت کاهش آفلود یا بهبود latency/ makespan سوق داد؛ انتخاب این ضرایب تأثیر مستقیم روی تعادل بین استفاده از منابع محلی و کیفیت سرویس دارد.


``` python
# -----------------------
# Reward function (episode-level)
# -----------------------
def compute_episode_reward(results, makespan, sim_time,
                           lambda_off=0.2, lambda_mk=0.01):
    if len(results) == 0:
        return 0.0, 0.0, 0.0, 0.0
    avg_qos = np.mean([r['qos'] for r in results])
    offload_ratio = np.mean([1.0 if r['is_offloaded'] else 0.0 for r in results])
    norm_mk = makespan / float(sim_time)
    reward = avg_qos - lambda_off * offload_ratio - lambda_mk * norm_mk
    return reward, avg_qos, offload_ratio, norm_mk

```



#### **۵. تابع `train_policy_on_simulator` (حلقه آموزش REINFORCE)**  

این تابع حلقهٔ آموزش مبتنی بر روش REINFORCE را پیاده‌سازی می‌کند: در هر اپیزود ابتدا `rollout_episode` فراخوانی می‌شود تا تصمیم‌ها و لاگ‌پروب‌ها گرفته شوند، سپس با اجرای شبیه‌ساز نتایج و makespan به‌دست می‌آید و از `compute_episode_reward` پاداش محاسبه می‌شود؛ یک baseline متحرک (EMA) برای کاهش واریانس استفاده شده و آدوانتیج = پاداش − baseline محاسبه می‌شود، در نهایت loss به‌صورت `-advantage * sum(log_probs)` ساخته شده و گرادیان‌گیری و آپدیت وزن‌ها انجام می‌شود. پارامترهایی مانند تعداد اپیزودها، نرخ یادگیری، نرخ اکتشاف (epsilon) و ضرایب جریمه قابل تنظیم هستند و مدل نهایی روی دیسک ذخیره می‌شود. تابع مراقبت‌هایی مانند رد کردن اپیزودهای بدون تسک نرم و decay کردن epsilon دارد؛ برای پایداری بیشتر می‌توان baseline پیچیده‌تر یا الگوریتم‌های actor-critic/PPO را جایگزین کرد.



```python
# -----------------------
# Training loop (REINFORCE)
# -----------------------
def train_policy_on_simulator(simulator, device_map, sim_time,
                              policy_net=None,
                              episodes=300, batch_size=8,
                              gamma=0.99, lr=1e-3,
                              save_path="rl_policy.pt",
                              print_every=20,
                              lambda_off=0.2, lambda_mk=0.01,
                              eps_start=0.2, eps_end=0.0, eps_decay=0.995):
    num_actions = len(simulator.edge_servers) + 1
    input_dim = 7
    if policy_net is None:
        policy_net = PolicyNet(input_dim=input_dim, hidden_dim=128, output_dim=num_actions)

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    running_baseline = None
    epsilon = eps_start

    for ep in range(1, episodes + 1):
        # rollout
        decisions, log_probs, _ = rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=epsilon)

        # If there were no soft tasks, skip update
        if len(log_probs) == 0:
            # still decay epsilon and optionally print
            epsilon = max(eps_end, epsilon * eps_decay)
            if ep % print_every == 0 or ep == 1:
                print(f"[RL] Ep {ep}/{episodes}  skipped (no soft tasks).")
            continue

        # run simulator with decisions
        results, makespan = simulator.run(decisions)

        reward, avg_qos, offload_ratio, norm_mk = compute_episode_reward(results, makespan, sim_time,
                                                                         lambda_off=lambda_off, lambda_mk=lambda_mk)

        # running baseline for variance reduction (exponential moving average)
        if running_baseline is None:
            running_baseline = reward
        else:
            running_baseline = 0.9 * running_baseline + 0.1 * reward

        advantage = reward - running_baseline

        # Ensure we have a tensor of log_probs stacked (each is 0-D tensor) and compute loss
        log_prob_tensor = torch.stack([lp for lp in log_probs])  # shape [N]
        loss = - advantage * log_prob_tensor.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # decay epsilon
        epsilon = max(eps_end, epsilon * eps_decay)

        if ep % print_every == 0 or ep == 1:
            print(f"[RL] Ep {ep}/{episodes}  reward={reward:.4f}  avgQoS={avg_qos:.4f} offload%={100*offload_ratio:.1f} makespan={makespan:.1f}")

    # save model
    torch.save(policy_net.state_dict(), save_path)
    print(f"[RL] Policy saved to {save_path}")
    return policy_net

```




#### **۶. تابع `evaluate_policy` (ارزیابی مدل آموزش‌دیده)**  

پس از اتمام آموزش، این تابع برای اطمینان از کارایی مدل در شرایط واقعی و بدون دخالت فاکتور شانس (اکتشاف تصادفی)، شبکه عصبی را در چندین نوبت (Run) تست می‌کند. در این مرحله، پارامتر Epsilon روی صفر تنظیم می‌شود تا شبکه همیشه بهترین تصمیمی را که یاد گرفته اتخاذ کند؛ سپس معیارهای کلیدی مانند میانگین QoS، نرخ برون‌سپاری و زمان کل اجرا محاسبه شده و میانگین آن‌ها به عنوان گزارش نهایی عملکرد مدل در آن سناریوی خاص ارائه می‌شود.


```python
# -----------------------
# Evaluate trained policy (single eval)
# -----------------------
def evaluate_policy(policy_net, simulator, device_map, sim_time, n_runs=5):
    all_results = []
    all_metrics = []
    for r in range(n_runs):
        decisions, _, _ = rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=0.0)
        results, makespan = simulator.run(decisions)
        reward, avg_qos, offload_ratio, norm_mk = compute_episode_reward(results, makespan, sim_time)
        all_results.append(pd.DataFrame(results))
        all_metrics.append({
            "Avg_QoS": avg_qos,
            "Offload_Ratio": offload_ratio * 100.0,
            "Makespan": makespan,
            "Reward": reward,
            "NumTasks": len(results)
        })
    df_metrics = pd.DataFrame(all_metrics)
    return all_results, df_metrics.mean().to_dict()

```



#### **۷. تابع `run_rl_for_scenario` (یکپارچه‌ساز سناریوها)**  

این تابع یک wrapper کامل برای اجرای فاز RL روی یک سناریوی مشخص است: ابتدا دایرکتوری مدل را می‌سازد و یک شبیه‌ساز (`GlobalSimulator`) ایجاد می‌کند، سپس تلاش می‌کند مدل موجود را بارگذاری کند و در صورت عدم موفقیت یا نبود فایل، آموزش را با `train_policy_on_simulator` انجام می‌دهد؛ پس از آموزش، سیاست ارزیابی شده و `RawData` و معیارهای خلاصه تولید می‌شوند تا با ساختار `summary_results` بقیهٔ pipeline یکپارچه شوند. خروجی شامل یک دیکشنری `summary` (با فیلدهایی مانند `Avg_QoS`, `System_Makespan`, `Schedulability_Rate`, `Offload_Ratio`, `RawData`) و همچنین شیءٔ شبیه‌ساز و مدل policy است؛ این تابع مناسب برای خودکارسازی آموزش/بارگذاری/ارزیابی و تولید خروجی نهایی برای هر سناریو است.


```python
# -----------------------
# Integration helper: for a scenario, train & evaluate & return summary
# -----------------------
def run_rl_for_scenario(s_name, iot_devs, edge_srvs, sim_time,
                        train_episodes=200, save_model_dir="models_rl"):
    os.makedirs(save_model_dir, exist_ok=True)
    sim = GlobalSimulator(iot_devs, edge_srvs, sim_time)
    device_map = {d.device_id: d for d in iot_devs}
    model_path = os.path.join(save_model_dir, f"policy_{s_name.replace(' ', '_')}.pt")

    # create or load policy
    policy = PolicyNet(input_dim=7, hidden_dim=128, output_dim=len(edge_srvs) + 1)
    if os.path.exists(model_path):
        try:
            policy.load_state_dict(torch.load(model_path))
            print(f"[RL] Loaded existing model for {s_name}.")
        except Exception as e:
            print("[RL] Failed to load model, training a new one:", e)
            policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)
    else:
        policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)

    # evaluate
    raw_res_list, metrics = evaluate_policy(policy, sim, device_map, sim_time, n_runs=3)
    # combine results for plotting compatibility with save_and_plot
    combined_raw = pd.concat(raw_res_list, ignore_index=True) if raw_res_list else pd.DataFrame()
    combined_raw["Scenario"] = s_name
    combined_raw["Method"] = "ITBS + RL"

    summary = {
        "Scenario": s_name,
        "Method": "ITBS + RL",
        "Avg_QoS": metrics.get("Avg_QoS", 0),
        "System_Makespan": metrics.get("Makespan", 0),
        "Schedulability_Rate": (combined_raw["is_schedulable"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "Offload_Ratio": (combined_raw["is_offloaded"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "RawData": combined_raw
    }
    return summary, sim, policy
```


---

### **بخش هشتم: تابع ‍`main` *‍*


``` python
# ==========================================
# Main Execution
# ==========================================

if __name__ == "__main__":
    SIMULATION_TIME = 2000
    summary_results = []
    iot_devices_map = {}

    scenarios_to_run = [
        {"name": "Scen_A_30IoT_5Edge", "iot": 30, "edge": 5},
        {"name": "Scen_B_100IoT_1Edge", "iot": 100, "edge": 1},
        {"name": "Scen_C_100IoT_5Edge", "iot": 100, "edge": 5},
        {"name": "Scen_D_100IoT_10Edge", "iot": 100, "edge": 10}
    ]

    for sc in scenarios_to_run:
        s_name = sc["name"]
        print(f"\n--- Generating scenario: {s_name} ---")

        iot_devs, edge_srvs = generate_scenario(
            s_name,
            num_iot=sc["iot"],
            num_edge=sc["edge"],
            hard_tasks_per_iot=20,
            simulation_time=SIMULATION_TIME
        )

        iot_devices_map[s_name] = iot_devs

        # Create a single simulator instance for baseline evaluations
        sim = GlobalSimulator(iot_devs, edge_srvs, SIMULATION_TIME)

        # --- Baseline 2: Pure ITBS ---
        print(f"[{s_name}] Running Baseline 2 (Pure ITBS)...")
        res_itbs, makespan_itbs = run_baseline_itbs(sim)

        # --- Baseline 1: Genetic Algorithm ---
        print(f"[{s_name}] Running Baseline 1 (Genetic Algorithm)...")
        res_ga, makespan_ga = run_baseline_ga(sim, pop_size=20, generations=10)

        # Add baseline results to summary_results (including raw task-level data)
        for method_name, raw_res, sys_mk in [
            ("Base 2: Pure ITBS", res_itbs, makespan_itbs),
            ("Base 1: GA", res_ga, makespan_ga)
        ]:
            df_raw = pd.DataFrame(raw_res)
            df_raw["Scenario"] = s_name
            df_raw["Method"] = method_name

            summary_results.append({
                "Scenario": s_name,
                "Method": method_name,
                "Avg_QoS": df_raw["qos"].mean() if not df_raw.empty else 0,
                "System_Makespan": sys_mk,
                "Schedulability_Rate": (
                    (df_raw["is_schedulable"].sum() / len(df_raw)) * 100
                    if not df_raw.empty else 0
                ),
                "Offload_Ratio": (
                    (df_raw["is_offloaded"].sum() / len(df_raw)) * 100
                    if not df_raw.empty else 0
                ),
                "RawData": df_raw
            })

        # --- Phase 2: ITBS + Reinforcement Learning ---
        print(f"[{s_name}] Training and evaluating ITBS + RL...")
        summary_rl, sim_obj, policy = run_rl_for_scenario(
            s_name,
            iot_devs,
            edge_srvs,
            SIMULATION_TIME,
            train_episodes=500
        )

        # Ensure RawData contains Scenario and Method columns
        if "RawData" in summary_rl and not summary_rl["RawData"].empty:
            summary_rl["RawData"]["Scenario"] = s_name
            summary_rl["RawData"]["Method"] = "ITBS + RL"

        summary_results.append(summary_rl)

    # Save result tables and generate plots
    print("\n--- Generating output files and plots ---")
    export_tasks_and_schedules(iot_devices_map)
    save_and_plot(summary_results, iot_devices_map)

    # Print final evaluation summary
    print("\n--- Summary of Evaluation Metrics ---")
    df_summary = pd.DataFrame(summary_results).drop(columns=["RawData"])
    print(df_summary.to_string(index=False))
```

### ۱. تعریف سناریوها (The Arena)

در ابتدا، ۴ سناریوی مختلف تعریف شده است که سیستم را در شرایط مختلف (از حالت خلوت با ۳۰ دستگاه تا حالت بسیار پرترافیک با ۱۰۰ دستگاه و تعداد متغیر سرورهای لبه) به چالش می‌کشد. متغیر `SIMULATION_TIME` هم بازه زمانی کل شبیه‌سازی را روی ۲۰۰۰ واحد تنظیم می‌کند.

### ۲. تولید داده و زیرساخت

کد به ازای هر سناریو، تابع `generate_scenario` را صدا می‌زند تا دستگاه‌های IoT و سرورها را خلق کند. سپس یک نمونه از `GlobalSimulator` ساخته می‌شود که نقش محیط فیزیکی شبیه‌سازی را بازی می‌کند.

### ۳. رقابت متدها (Benchmark)

در هر مرحله، سه رویکرد مختلف روی یک سناریوی یکسان با هم مقایسه می‌شوند:

- **Base 2 (ITBS):** یک روش پایه و احتمالا مبتنی بر الگوریتم‌های ابتکاری (Heuristic).
    
- **Base 1 (GA):** استفاده از الگوریتم ژنتیک برای یافتن بهترین زمان‌بندی.
    
- **ITBS + RL:** روش پیشنهادی شما که در آن هوش مصنوعی (یادگیری تقویت‌پذیری) تلاش می‌کند با آموزش دیدن در ۵۰۰ اپیزود، بهترین تصمیمات برون‌سپاری را بگیرد.
    

### ۴. جمع‌آوری و یکسان‌سازی داده‌ها

نتایج هر سه متد (شامل نرخ موفقیت، زمان اتمام و کیفیت سرویس) در یک لیست بزرگ به نام `summary_results` ذخیره می‌شود. کد با دقت بالایی داده‌های خام (`RawData`) را هم نگه می‌دارد تا بعداً بتوان تحلیل‌های آماری دقیق‌تری روی آن‌ها انجام داد.

### ۵. خروجی نهایی و گزارش‌گیری

پس از اتمام تمام سناریوها، دو کار مهم انجام می‌شود:

- **Export:** نتایج و جداول زمان‌بندی در فایل‌های خروجی ذخیره می‌شوند.
    
- **Visualization:** تابع `save_and_plot` (که قبلاً بررسی کردیم) فراخوانی می‌شود تا تمام آن نمودارهای مقایسه‌ای زیبا تولید شوند.
    
- **Summary Table:** در نهایت یک جدول متنی تمیز در کنسول چاپ می‌شود که دید کلی از عملکرد متدها به شما می‌دهد.
    

---

## نمودار‌ها و نتیجه‌گیری



### ۱. نمودار کیفیت خدمات وظایف (Task QoS Distribution)

این نمودار (Box Plot) پراکندگی کیفیت خدمات را برای تک‌تک وظایف نشان می‌دهد.

- **سناریوی A:** روش‌های **GA** و **ITBS + RL** عملکرد بسیار پایداری دارند و اکثر وظایف با QoS نزدیک به **۱.۰** اجرا شده‌اند. اما روش **Pure ITBS** پراکندگی بسیار زیادی دارد که نشان‌دهنده عدم اطمینان در این روش است.
    
- **سناریوهای پرکار (B, C, D):** با افزایش تعداد دستگاه‌ها به ۱۰۰، سیستم دچار اشباع شده و میانه (Median) QoS در هر سه روش به سمت **صفر** میل می‌کند. این نشان می‌دهد که در ترافیک بالا، اکثر وظایف نرم ددلاین خود را از دست می‌دهند. با این حال، در سناریوی D، روش **RL** توانسته است بخش کوچکی از وظایف را با کیفیت بهتری نسبت به بقیه حفظ کند.
- 
    ![[2_Tasks_QoS_Distribution.png]]

### ۲. نمودار میانگین کیفیت خدمات سامانه (System Avg QoS)

این نمودار دید کلی از کارایی کل سیستم را ارائه می‌دهد.

- **برتری در سناریوی سبک:** در سناریوی A (۳۰ دستگاه)، روش **GA** بهترین عملکرد را دارد، اما روش **RL** نیز با فاصله اندکی در رتبه دوم قرار گرفته و بسیار بهتر از ITBS ساده عمل می‌کند.  چون در محیط‌های خلوت، فرصت کافی برای پیدا کردن بهترین ترکیب برون‌سپاری را دارد.

- **پایداری در مقیاس بالا:** نکته کلیدی اینجاست که در سناریوهای C و D (با افزایش تعداد سرورهای لبه)، روش **ITBS + RL** به تدریج از GA پیشی می‌گیرد. این نشان می‌دهد که یادگیری تقویت‌پذیری (RL) با افزایش منابع لبه، بهتر از الگوریتم ژنتیک می‌تواند استراتژی برون‌سپاری را بهینه کند.
-
    

![[1_System_Avg_QoS.png]]

### ۳. نمودار زمان اتمام کل وظایف (System Makespan)

این نمودار نشان‌دهنده سرعت سیستم در تخلیه صف وظایف است (مقدار کمتر بهتر است).

- **ضعف GA در محدودیت منابع:** در سناریوی B که ۱۰۰ دستگاه تنها به ۱ سرور لبه متصل هستند، روش **GA** بدترین زمان (بیشترین Makespan) را دارد.
    
- **عملکرد درخشان RL:** در سناریوی D (۱۰ سرور لبه)، روش **ITBS + RL** کمترین زمان Makespan را ثبت کرده است. این یعنی RL توانسته وظایف را به شکلی متعادل بین سرورها توزیع کند تا کل کارها سریع‌تر تمام شوند.
    
![[3_System_Makespan.png]]


### ۴. نمودار نرخ زمان‌بندی‌پذیری وظایف نرم (Soft Schedulability Rate)

این نمودار درصد وظایفی که توانسته‌اند قبل از ددلاین اجرا شوند را نشان می‌دهد.

- در سناریوی A، حدود **۷۵٪** وظایف در GA و **۵۵٪** در RL موفق بوده‌اند.
    
- در سناریوهای سنگین (B تا D)، این نرخ به زیر ۲۰٪ سقوط می‌کند. با این حال، روند صعودی **RL** در سناریوهای C و D کاملاً مشهود است؛ یعنی RL با افزایش منابع، نرخ موفقیت را بهتر از سایر روش‌ها بهبود می‌دهد.
    ![[4_Soft_Schedulability.png]]



### ۵. نمودار نسبت وظایف بارسپاری شده (Offload Ratio)

این نمودار استراتژی تصمیم‌گیری هر متد را فاش می‌کند.

- در **GA (الگوریتم تهاجمی):** روش GA درصد بسیار بالایی از وظایف (بین ۸۰ تا ۹۰ درصد) را به لبه می‌فرستد. این کار باعث فشار زیاد به سرورهای لبه می‌شود.
    
- در **RL (الگوریتم هوشمند):** روش **RL** گزینشی‌تر عمل می‌کند (حدود ۶۰ تا ۷۰ درصد). RL یاد گرفته است که برون‌سپاری بیش از حد لزوماً به معنای QoS بهتر نیست و گاهی اجرای محلی به دلیل ترافیک شبکه به صرفه‌تر است.
    
![[5_Offload_Ratio_By_Method.png]]


### ۶. نمودار زمان‌بندی‌پذیری وظایف سخت (Hard Schedulability)

- همانطور که در نمودار مشاهده می‌شود، تمامی متدها در تمامی سناریوها به نرخ **۱۰۰٪** رسیده‌اند.
    
- **تحلیل:** این به دلیل طراحی هوشمندانه کد شماست. از آنجایی که وظایف سخت (Hard Tasks) قبل از شروع شبیه‌سازی با استفاده از الگوریتم **EDF** و اثبات آفلاین زمان‌بندی می‌شوند، سیستم تضمین می‌کند که هیچ وظیفه بحرانی (Hard) با شکست مواجه نشود. این یک نقطه قوت برای پایداری سیستم است.
    
![[6_Hard_Schedulability_By_Method.png]]
---

### جمع‌بندی نهایی

1. **روش GA:** برای سناریوهای کوچک با منابع محدود عالی است اما در ترافیک بالا، سیستم را با بارسپاری بیش از حد (Over-offloading) دچار گلوگاه می‌کند.
    
2. **روش ITBS + RL:** در سناریوهای پیچیده و مقیاس‌پذیر (تعداد بالای سرور و دستگاه)، هوشمندتر عمل کرده، زمان Makespan را کاهش داده و QoS پایدارتری ارائه می‌دهد. بخش ITBS تضمین می‌کند که سیستم کرش نکند و کارهای سخت انجام شوند، و بخش RL کمک می‌کند تا در زمان ترافیک سنگین، از سرورهای لبه برای جلوگیری از افت کیفیت کارهای نرم استفاده شود.
    
3. **سیستم کلی:** سیستم در سناریوی ۳۰ دستگاه بسیار کارآمد است، اما برای ۱۰۰ دستگاه، نیاز به منابع لبه بیشتری (بیش از ۱۰ سرور) یا بهینه‌سازی ددلاین‌ها دارد تا QoS بهبود یابد.

4. همان‌طور که در نمودار دوم دیدیم، Pure ITBS توانست با کیفیت قابل قبولی کار کند. الگوریتم ITBS ذاتاًبرای این طراحی شده که از زمان‌های خالیِ پردازنده (Slack Time) به بهینه‌ترین شکل برای اجرای سریع کارهای ناگهانی استفاده کند. وقتی سیستم بیش از حد شلوغ نباشد و به سرور نیاز نباشد، ITBS می‌تواند پاسخگویی بسیار سریعی (Fast Response Time) ارائه دهد.
5.  برخلاف GA که به شدت تهاجمی عمل می‌کند، RL نرخ برون‌سپاری معقول‌تری دارد (نمودار ۵). این یعنی RL یاد گرفته که "همیشه برون‌سپاری راه حل نیست".

6. **پایداری در شرایط سخت:** در سناریوهای سنگین (۱۰۰ دستگاه)، RL توانسته است Makespan را در سطح پایین‌تری نسبت به GA نگه دارد (نمودار ۳)، که نشان‌دهنده مدیریت بهتر منابع در زمان شلوغی است.
     
    

#### خلاصه: چه زمانی از RL استفاده کنیم؟

اگر سیستم شما نیاز دارد در **کمتر از یک میلی‌ثانیه** تصمیم بگیرد، با **تغییرات ناگهانی ترافیک** روبروست و باید **چندین فاکتور متضاد** (مثل مصرف انرژی و سرعت) را همزمان مدیریت کند، **Reinforcement Learning** بی‌رقیب است.

___


