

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


در ادامه توضیحات کامل و دقیق کلاس `GlobalSimulator` یا همان «شبیه‌ساز جامع سیستم» ارائه شده است. این بخش از کد، قلب محاسباتی پروژه است که پس از اتخاذ تصمیمات توسط الگوریتم هوشمند، واقعیت فیزیکی سیستم (شامل زمان‌بندی پردازنده، صف‌بندی شبکه و سرورها) را شبیه‌سازی می‌کند تا نتایج واقعی (میزان تاخیر، کیفیت سرویس و ...) به دست آید.

---

### ۱. متد سازنده (`__init__`)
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



### ۲. متد اجرا (`run`) - بخش اول: توزیع وظایف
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



### ۳. بخش دوم: شبیه‌سازی اجرای محلی (Local Execution)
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



### ۴. بخش سوم: شبیه‌سازی اجرای در لبه (Edge Execution)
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




### **بخش 4: الگوریتم‌های پایه (Baseline Algorithms)**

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







این بخش مسئول **تولید خروجی‌ها و گزارش‌های نهایی** پروژه است. پس از اینکه سناریوها تولید شدند و شبیه‌سازی‌ها انجام گرفتند، نیاز است که مشخصات دقیق وظایف (Task Specifications) و نمونه‌ای از زمانبندی آفلاین (برای اثبات صحت عملکرد EDF) در قالب فایل‌های اکسل (CSV) ذخیره شوند تا در گزارش نهایی یا تحلیل‌های بعدی مورد استفاده قرار گیرند.

در ادامه، توضیحات خط‌به‌خط و منطق عملکرد این تابع آورده شده است:

### تابع `export_tasks_and_schedules`

این تابع تمامی داده‌های مربوط به دستگاه‌های IoT و وظایفشان را دریافت کرده و دو فایل خروجی مهم تولید می‌کند.

#### ۱. ورودی و متغیرهای اولیه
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

#### ۲. حلقه‌های استخراج داده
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

#### ۳. جمع‌آوری داده‌های وظایف سخت (Hard Tasks)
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

#### ۴. جمع‌آوری داده‌های وظایف نرم (Soft Tasks)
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

#### ۵. ذخیره‌سازی فایل مشخصات وظایف (Tasks_Specifications.csv)
```python
    # تبدیل لیست داده‌ها به DataFrame پانداز و ذخیره در فایل CSV
    pd.DataFrame(all_tasks_data).to_csv("Tasks_Specifications.csv", index=False, encoding='utf-8-sig')
    print("✅ Tasks specification table saved.")
```
*   از کتابخانه `pandas` برای تبدیل لیست دیکشنری‌ها به یک جدول منظم استفاده می‌شود.
*   فایل `Tasks_Specifications.csv` ساخته می‌شود که شامل تمام جزئیات وظایف تولید شده در شبیه‌سازی است.

#### ۶. ذخیره‌سازی فایل نمونه زمانبندی (Offline_Schedule_Sample.csv)
```python
    # ذخیره لاگ زمانبندی آفلاین نمونه (اگر موجود باشد)
    if sample_device_schedule:
        pd.DataFrame(sample_device_schedule).to_csv(f"Offline_Schedule_Sample_{sample_device_name}.csv", index=False)
        print(f"✅ Offline schedule proof log for {sample_device_name} has been generated.")
```
*   اگر در مراحل قبل لاگی پیدا شده باشد، آن را در یک فایل جداگانه با نام دستگاه (مثلاً `Offline_Schedule_Sample_Device_0.csv`) ذخیره می‌کند.
*   این فایل نشان می‌دهد در هر "تیک" زمانی، کدام وظیفه سخت اجرا شده و آیا مهلتی از دست رفته است یا خیر (که طبق الگوریتم EDF نباید از دست برود).



### **خلاصه خروجی‌های این بخش:**

1.  **فایل `Tasks_Specifications.csv`:** جدولی جامع از تمام وظایف (سخت و نرم)، زمان‌های ورود، اجرا و مهلت‌ها. مناسب برای بررسی توزیع بار کاری.
2.  **فایل `Offline_Schedule_Sample_X.csv`:** یک فایل لاگ دقیق برای **یک** دستگاه نمونه که نشان می‌دهد زمانبندی آفلاین وظایف سخت چگونه انجام شده است.



---




در اینجا توضیحات کامل و دقیق عملکرد تابع `generate_offline_edf_schedule` ارائه شده است. 

این تابع قلب تپنده بخش "تضمین زمان‌بندی" (Hard Real-Time Guarantee) در پروژه است. هدف آن شبیه‌سازی دقیق رفتار پردازنده برای وظایف سخت (Periodic) است تا اثبات کند که با الگوریتم EDF، هیچ مهلتی از دست نمی‌رود.

### تعریف تابع و مقداردهی اولیه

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



### حلقه اصلی شبیه‌سازی (Time Loop)

این حلقه زمان را به صورت گسسته (تیک‌به‌تیک) جلو می‌برد. در هر تیک، وضعیت سیستم بررسی و به‌روزرسانی می‌شود.

```python
    for current_time in range(sim_window):
```

**توضیحات:**
متغیر `current_time` از صفر تا انتهای پنجره شبیه‌سازی حرکت می‌کند. تمام تصمیمات زمان‌بندی در داخل این حلقه گرفته می‌شود.



### گام ۱: بررسی ورود وظایف جدید (Task Arrival)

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



### گام ۲: بررسی ایمنی (Deadline Miss Check)

این بخش برای اطمینان از صحت سیستم است. اگر وظیفه‌ای در صف باشد که زمان حال از مهلتش گذشته باشد، یعنی زمان‌بندی شکست خورده است.

```python
        for job in ready_queue:
            if current_time >= job['abs_deadline'] and job['rem_time'] > 0:
                return False, []
```

**توضیحات:**
روی تمام وظایف موجود در صف گردش می‌کنیم. اگر برای هر وظیفه، زمان فعلی از `abs_deadline` عبور کرده باشد اما هنوز `rem_time` (زمان باقی‌مانده اجرا) بزرگتر از صفر باشد، یعنی مهلت از دست رفته است (Deadline Miss). در این صورت تابع بلافاصله `False` برمی‌گرداند.



### گام ۳: منطق اصلی EDF و اجرا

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



### گام ۴: مدیریت زمان بیکاری (Idle Time)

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



### بازگشت نتیجه نهایی

پس از اتمام حلقه زمان، اگر هیچ خطایی رخ نداده باشد، نتیجه موفقیت‌آمیز برگردانده می‌شود.

```python
    return True, schedule_log
```

**توضیحات:**
تابع یک تاپل برمی‌گرداند: مقدار `True` نشان‌دهنده این است که تمام وظایف در تمام طول شبیه‌سازی بدون از دست دادن مهلت اجرا شده‌اند و `schedule_log` تاریخچه کامل این اجرا را در اختیار سیستم قرار می‌دهد.