/*
 * CME 3205 - İŞLETİM SİSTEMLERİ ÖDEVİ
 * FİYAT TAHMİN SUNUCUSU (Çoklu İstemci Destekli)
 *
 * Derleme Komutu: gcc assignment.c -o assignment -lpthread
 * Çalıştırma:     ./assignment
 * İstemci (Test): telnet localhost 60000
 */

#include <arpa/inet.h>
#include <ctype.h>
#include <float.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

// --- GENEL AYARLAR (PDF'te istenen sabitler) ---
#define HOUS_CSV "Housing.csv"
#define STUD_CSV "Student_Performance.csv"
#define MULT_CSV "multiple_linear_regression_dataset.csv"

int PORT_NUMBER = 60000;        // Sunucunun dinleyeceği port
int MAX_SAMPLES = 10000;        // Maksimum satır sayısı
int MAX_FEATURES = 100;         // Maksimum özellik (sütun) sayısı
int STRING_BUFFER_LIMIT = 100;  // String okuma limiti
int PREPROC_THREAD_LIMIT = 128; // Normalizasyon için thread limiti
int COEFF_THREAD_LIMIT = 128;   // Katsayı hesabı için thread limiti

// Thread'lerin ekrana aynı anda yazıp görüntüyü bozmasını engellemek için Mutex
// kilidi
pthread_mutex_t print_mutex = PTHREAD_MUTEX_INITIALIZER;

// --- VERİ YAPILARI (STRUCTS) ---

// Her bir sütunun (Feature) özelliklerini tutan yapı
typedef struct {
  char name[100];    // Sütun adı (örn: price, area)
  int is_numeric;    // 1 ise sayısal, 0 ise kategorik
  int is_target;     // 1 ise bu hedef (tahmin edilecek) sütundur
  double min_val;    // Normalizasyon için minimum değer
  double max_val;    // Normalizasyon için maksimum değer
  int feature_index; // X matrisindeki sütun indeksi
} ColumnInfo;

// Tüm veri setini ve model bilgilerini tutan ana yapı
typedef struct {
  char dataset_name[100]; // Veri seti adı (örn: Housing)
  int num_samples;        // Satır sayısı
  int num_features;  // X matrisindeki toplam özellik sayısı (Bias + One-hot
                     // dahil)
  int total_columns; // CSV dosyasındaki ham sütun sayısı

  ColumnInfo *columns; // Sütun bilgileri dizisi

  double **X; // Tasarım Matrisi (Girdiler - Normalize edilmiş)
  double *y;  // Hedef Vektörü (Çıktılar - Normalize edilmiş)

  char ***raw_data; // Kategorik verileri ilk başta string olarak tutmak için

  double *coefficients; // Modelin öğrendiği Beta (katsayı) değerleri
  int num_coefficients;
  int target_index; // Hedef sütunun dizideki yeri
} Dataset;

// Thread Argüman Yapıları (Thread'lere veri göndermek için)

// Kategorik dönüşüm (Encoding) thread'i için argümanlar
typedef struct {
  Dataset *ds;
  int col_index;
  FILE *out;     // Logları socket'e yazmak için dosya akışı
  int thread_id; // Ekrana C1, C2 yazmak için ID
} EncodeThreadArgs;

// Normalizasyon thread'i için argümanlar
typedef struct {
  Dataset *ds;
  int column_index;
  FILE *out;
  int thread_id; // Ekrana N1, N2 yazmak için ID
} NormThreadArgs;

// Katsayı hesaplama (Training) thread'i için argümanlar
typedef struct {
  Dataset *ds;
  int j; // Hangi katsayı (satır) hesaplanacak
  int n_samples;
  int n_features;
  double **XtX; // Ortak bellek: X devriği * X
  double *Xty;  // Ortak bellek: X devriği * y
  FILE *out;
  int thread_id;
} CoeffThreadArgs;

// İstemci bağlantısı için thread argümanı
typedef struct {
  int socket_fd;
  int client_id;
} ClientThreadArgs;

// --- FONKSİYON PROTOTİPLERİ ---
void trim_inplace(char *s);
void to_lowercase(char *str);
double parse_numerical_value(const char *str);
int try_parse_double(const char *str, double *out);
int get_number_of_lines(const char *filepath);
void check_data_files_is_exist();
void format_comma(
    double val,
    char *buffer); // Sayıları virgülle ayırmak için (örn: 1,000,000)

void load_dataset_structure(Dataset *ds, const char *dataset_name,
                            const char *filepath, FILE *out);
void encode_categorical_columns_with_threads(Dataset *ds, FILE *out);
void normalize_numeric_columns_with_threads(Dataset *ds, FILE *out);
void train_dataset(Dataset *ds, FILE *out);

// Sunucu Mantığı
void start_server();
void *handle_client(void *arg);
void perform_prediction_session(Dataset *ds, FILE *in_stream, FILE *out_stream);

// --- MAIN FONKSİYONU ---
int main() {
  // 1. Dosyaların varlığını kontrol et
  check_data_files_is_exist();

  // 2. Sunucuyu başlat (Program burada döngüye girer)
  start_server();

  return 0;
}

// --- YARDIMCI FONKSİYONLAR ---

// String'in başındaki ve sonundaki boşlukları temizler
void trim_inplace(char *s) {
  if (!s)
    return;
  while (*s && isspace((unsigned char)*s))
    memmove(s, s + 1, strlen(s));
  size_t n = strlen(s);
  while (n > 0 && isspace((unsigned char)s[n - 1])) {
    s[n - 1] = '\0';
    n--;
  }
}

// String'i küçük harfe çevirir
void to_lowercase(char *str) {
  for (int i = 0; str[i]; i++)
    str[i] = tolower(str[i]);
}

// String'in sayı olup olmadığını kontrol eder
int try_parse_double(const char *str, double *out) {
  char *endptr;
  double val = strtod(str, &endptr);
  if (str == endptr || *endptr != '\0')
    return 0; // Sayı değil
  if (out)
    *out = val;
  return 1; // Sayı
}

double parse_numerical_value(const char *str) {
  char *endptr;
  double result = strtod(str, &endptr);
  return result;
}

// Dosyadaki satır sayısını bulur
int get_number_of_lines(const char *filepath) {
  FILE *fp = fopen(filepath, "r");
  if (!fp)
    return 0;
  int count = 0;
  char buffer[4096];
  while (fgets(buffer, sizeof(buffer), fp))
    count++;
  fclose(fp);
  return count > 0 ? count - 1 : 0; // Başlık satırını çıkar
}

// Gerekli 3 CSV dosyasının klasörde olup olmadığını kontrol eder
void check_data_files_is_exist() {
  FILE *f1 = fopen(HOUS_CSV, "r");
  FILE *f2 = fopen(STUD_CSV, "r");
  FILE *f3 = fopen(MULT_CSV, "r");
  if (!f1 || !f2 || !f3) {
    fprintf(stderr,
            "HATA: Veri seti dosyalarından biri veya birkaçı eksik! Lütfen 3 "
            "CSV dosyasının da klasörde olduğundan emin olun.\n");
    exit(1);
  }
  if (f1)
    fclose(f1);
  if (f2)
    fclose(f2);
  if (f3)
    fclose(f3);
}

// Para birimi gibi büyük sayıları virgülle formatlar (Örn: 9,782,545.05)
void format_comma(double val, char *buffer) {
  double integerPart;
  double fractionalPart = modf(val, &integerPart);
  long long n = (long long)integerPart;

  char temp[50];
  sprintf(temp, "%lld", n);
  int len = strlen(temp);
  int commas = (len - 1) / 3;
  int new_len = len + commas;

  int j = new_len;
  buffer[j] = '\0';
  int k = 0;
  for (int i = len - 1; i >= 0; i--) {
    buffer[--j] = temp[i];
    k++;
    if (k == 3 && i > 0) {
      buffer[--j] = ',';
      k = 0;
    }
  }
  // Ondalık kısmı ekle
  char frac[10];
  sprintf(frac, "%.2f", fabs(fractionalPart));
  strcat(buffer, frac + 1);
}

// --- DATASET YÜKLEME VE ANALİZ ---

void load_dataset_structure(Dataset *ds, const char *dataset_name,
                            const char *filepath, FILE *out) {
  strcpy(ds->dataset_name, dataset_name);

  // PDF formatına uygun loglar (Socket'e yazılır)
  fprintf(out, "Checking dataset...\n");
  fprintf(out, "[OK] File \"%s\" found.\n", filepath);
  fprintf(out, "Reading file...\n");

  ds->num_samples = get_number_of_lines(filepath);
  if (ds->num_samples > MAX_SAMPLES)
    ds->num_samples = MAX_SAMPLES;

  FILE *fp = fopen(filepath, "r");
  ds->columns = (ColumnInfo *)malloc(MAX_FEATURES * sizeof(ColumnInfo));

  char line[4096];
  fgets(line, sizeof(line), fp); // Header (Başlık) satırını oku

  // Sütunları analiz et
  int total_columns = 0;
  char *token = strtok(line, ",\r\n");
  while (token != NULL && total_columns < MAX_FEATURES) {
    strcpy(ds->columns[total_columns].name, token);
    trim_inplace(ds->columns[total_columns].name);
    ds->columns[total_columns].is_numeric =
        1; // Varsayılan olarak numerik kabul et
    ds->columns[total_columns].is_target = 0;
    ds->columns[total_columns].min_val = DBL_MAX;
    ds->columns[total_columns].max_val = -DBL_MAX;
    total_columns++;
    token = strtok(NULL, ",\r\n");
  }
  ds->total_columns = total_columns;
  ds->target_index = total_columns - 1; // Son sütun hedef kabul edilir
  ds->columns[ds->target_index].is_target = 1;

  fprintf(out, "%d rows loaded.\n", ds->num_samples);
  fprintf(out, "%d columns detected.\n", total_columns);

  // Özellik sayısını hesapla (Housing datasetindeki özel furnishing kuralı için
  // +3 yer aç)
  int total_features = 1; // Bias (B0) için 1 yer
  for (int i = 0; i < total_columns; i++) {
    if (ds->columns[i].is_target)
      continue;
    if (strcmp(ds->dataset_name, "Housing") == 0 &&
        strcmp(ds->columns[i].name, "furnishingstatus") == 0) {
      total_features += 3; // One-hot encoding için 3 sütun
    } else {
      total_features += 1;
    }
  }
  ds->num_features = total_features;
  ds->num_coefficients = total_features;

  // Bellek ayırma (Allocation)
  ds->X = (double **)malloc(ds->num_samples * sizeof(double *));
  for (int i = 0; i < ds->num_samples; i++) {
    ds->X[i] = (double *)calloc(ds->num_features, sizeof(double));
    ds->X[i][0] = 1.0; // Bias terimi (X0 = 1)
  }
  ds->y = (double *)malloc(ds->num_samples * sizeof(double));
  ds->raw_data = (char ***)malloc(ds->num_samples * sizeof(char **));
  for (int i = 0; i < ds->num_samples; i++) {
    ds->raw_data[i] = (char **)malloc(total_columns * sizeof(char *));
    for (int j = 0; j < total_columns; j++)
      ds->raw_data[i][j] = NULL;
  }

  // Satır satır verileri oku
  int row = 0;
  int feature_counter = 1;

  while (fgets(line, sizeof(line), fp) && row < ds->num_samples) {
    int col = 0;
    int curr_feat = feature_counter;
    token = strtok(line, ",\r\n");
    while (token != NULL && col < total_columns) {
      char *clean_token = strdup(token);
      trim_inplace(clean_token);
      to_lowercase(clean_token);
      ds->raw_data[row][col] = clean_token;
      ColumnInfo *cinfo = &ds->columns[col];

      if (cinfo->is_target) {
        // Hedef değişkeni oku ve min/max güncelle
        ds->y[row] = parse_numerical_value(clean_token);
        if (ds->y[row] < cinfo->min_val)
          cinfo->min_val = ds->y[row];
        if (ds->y[row] > cinfo->max_val)
          cinfo->max_val = ds->y[row];
      } else {
        int is_furn = (strcmp(ds->dataset_name, "Housing") == 0 &&
                       strcmp(cinfo->name, "furnishingstatus") == 0);
        double val;
        if (!is_furn && try_parse_double(clean_token, &val)) {
          // Numerik veri
          cinfo->is_numeric = 1;
          ds->X[row][curr_feat] = val;
          if (row == 0)
            cinfo->feature_index = curr_feat;
          curr_feat++;
          if (val < cinfo->min_val)
            cinfo->min_val = val;
          if (val > cinfo->max_val)
            cinfo->max_val = val;
        } else {
          // Kategorik veri (Daha sonra thread ile işlenecek)
          cinfo->is_numeric = 0;
          if (row == 0)
            cinfo->feature_index = curr_feat;
          if (is_furn)
            curr_feat += 3; // Furnishing için 3 atla
          else
            curr_feat += 1;
        }
      }
      col++;
      token = strtok(NULL, ",\r\n");
    }
    row++;
  }
  fclose(fp);

  // Sütun Analiz Raporunu Yazdır
  fprintf(out, "Column analysis:\n");
  for (int i = 0; i < ds->total_columns; i++) {
    ColumnInfo *c = &ds->columns[i];
    if (c->is_target) {
      fprintf(out, "%s : numeric (TARGET)\n", c->name);
    } else if (c->is_numeric) {
      fprintf(out, "%s : numeric\n", c->name);
    } else {
      // Housing furnishingstatus için özel çıktı
      if (strcmp(ds->dataset_name, "Housing") == 0 &&
          strcmp(c->name, "furnishingstatus") == 0) {
        fprintf(out,
                "%s : categorical (furnished, semi-furnished,\nunfurnished)\n",
                c->name);
      } else {
        fprintf(out, "%s : categorical (yes/no)\n", c->name);
      }
    }
  }
}

// --- THREAD İLE KATEGORİK DÖNÜŞÜM (ENCODING) ---

void *encode_worker(void *arg) {
  EncodeThreadArgs *args = (EncodeThreadArgs *)arg;
  Dataset *ds = args->ds;
  int col = args->col_index;
  ColumnInfo *cinfo = &ds->columns[col];

  // Loglama (Mutex ile korunmalı)
  pthread_mutex_lock(&print_mutex);
  if (strcmp(ds->dataset_name, "Housing") == 0 &&
      strcmp(cinfo->name, "furnishingstatus") == 0) {
    fprintf(args->out,
            "[Thread C%d] furnishingstatus (SPECIAL RULE):\nfurnished -> "
            "2\nsemi-furnished -> 1\nunfurnished -> 0\n",
            args->thread_id);
  } else {
    fprintf(args->out, "[Thread C%d] %s: yes/no -> 1/0\n", args->thread_id,
            cinfo->name);
  }
  pthread_mutex_unlock(&print_mutex);

  // Dönüşüm işlemi
  for (int i = 0; i < ds->num_samples; i++) {
    char *val = ds->raw_data[i][col];
    if (!val)
      continue;

    int f = cinfo->feature_index;
    // Özel Kural: Housing -> furnishingstatus (3 sütunlu one-hot)
    if (strcmp(ds->dataset_name, "Housing") == 0 &&
        strcmp(cinfo->name, "furnishingstatus") == 0) {
      if (strcmp(val, "furnished") == 0) {
        ds->X[i][f] = 1;
        ds->X[i][f + 1] = 0;
        ds->X[i][f + 2] = 0;
      } else if (strcmp(val, "semi-furnished") == 0) {
        ds->X[i][f] = 0;
        ds->X[i][f + 1] = 1;
        ds->X[i][f + 2] = 0;
      } else {
        ds->X[i][f] = 0;
        ds->X[i][f + 1] = 0;
        ds->X[i][f + 2] = 1;
      }
    } else {
      // Standart yes/no dönüşümü
      if (strcmp(val, "yes") == 0)
        ds->X[i][f] = 1.0;
      else if (strcmp(val, "no") == 0)
        ds->X[i][f] = 0.0;
      else
        ds->X[i][f] = 0.0;
    }
  }
  return NULL;
}

void encode_categorical_columns_with_threads(Dataset *ds, FILE *out) {
  fprintf(out, "Starting attribute-level categorical encoding...\n");
  pthread_t threads[MAX_FEATURES];
  EncodeThreadArgs args[MAX_FEATURES];
  int t_count = 0;

  for (int i = 0; i < ds->total_columns; i++) {
    // Numerik olmayan sütunlar için thread oluştur
    if (!ds->columns[i].is_target && !ds->columns[i].is_numeric) {
      args[t_count].ds = ds;
      args[t_count].col_index = i;
      args[t_count].out = out;
      args[t_count].thread_id = t_count + 1;
      pthread_create(&threads[t_count], NULL, encode_worker, &args[t_count]);
      t_count++;
    }
  }
  // Tüm thread'lerin bitmesini bekle
  for (int i = 0; i < t_count; i++)
    pthread_join(threads[i], NULL);
  fprintf(out, "[OK] All categorical encoding threads completed.\n");
}

// --- THREAD İLE NORMALİZASYON (MIN-MAX) ---

void *norm_worker(void *arg) {
  NormThreadArgs *args = (NormThreadArgs *)arg;
  Dataset *ds = args->ds;
  ColumnInfo *col = &ds->columns[args->column_index];
  int n = ds->num_samples;

  // Loglama
  pthread_mutex_lock(&print_mutex);
  if (col->is_target) {
    fprintf(args->out,
            "[Thread N%d] Normalizing %s (TARGET)... ymin=%.0f\nymax=%.0f\n",
            args->thread_id, col->name, col->min_val, col->max_val);
  } else {
    fprintf(args->out, "[Thread N%d] Normalizing %s... xmin=%.0f xmax=%.0f\n",
            args->thread_id, col->name, col->min_val, col->max_val);
  }
  pthread_mutex_unlock(&print_mutex);

  // Min-Max Normalizasyon Formülü: (x - min) / (max - min)
  if (col->is_target) {
    if (col->max_val - col->min_val < 1e-9)
      return NULL; // Bölme hatası (sıfıra bölüm) önlemi
    for (int i = 0; i < n; i++)
      ds->y[i] = (ds->y[i] - col->min_val) / (col->max_val - col->min_val);
  } else {
    int f = col->feature_index;
    if (col->max_val - col->min_val < 1e-9) {
      for (int i = 0; i < n; i++)
        ds->X[i][f] = 0.0;
      return NULL;
    }
    for (int i = 0; i < n; i++)
      ds->X[i][f] =
          (ds->X[i][f] - col->min_val) / (col->max_val - col->min_val);
  }
  return NULL;
}

void normalize_numeric_columns_with_threads(Dataset *ds, FILE *out) {
  fprintf(out, "Starting numeric normalization threads...\n");
  pthread_t threads[PREPROC_THREAD_LIMIT];
  NormThreadArgs args[PREPROC_THREAD_LIMIT];
  int t_count = 0;

  for (int i = 0; i < ds->total_columns; i++) {
    // Numerik veya Hedef sütunlar için thread oluştur
    if (ds->columns[i].is_numeric || ds->columns[i].is_target) {
      args[t_count].ds = ds;
      args[t_count].column_index = i;
      args[t_count].out = out;
      args[t_count].thread_id = t_count + 1;
      pthread_create(&threads[t_count], NULL, norm_worker, &args[t_count]);
      t_count++;
    }
  }
  // Bekle
  for (int i = 0; i < t_count; i++)
    pthread_join(threads[i], NULL);
  fprintf(out, "[OK] All normalization threads completed.\n");
  fprintf(out, "Building normalized feature matrix X_norm...\n");
  fprintf(out, "Building normalized target vector y_norm...\n");
}

// --- THREAD İLE MODEL EĞİTİMİ (KATSAYI HESAPLAMA) ---

void *coeff_worker(void *arg) {
  CoeffThreadArgs *args = (CoeffThreadArgs *)arg;
  Dataset *ds = args->ds;
  int j = args->j; // Hangi katsayı için çalışıyoruz?

  // Loglama için özellik ismini bulma mantığı
  char feat_name[50];
  if (j == 0)
    strcpy(feat_name, "bias");
  else {
    int found = 0;
    for (int c = 0; c < ds->total_columns; c++) {
      if (ds->columns[c].is_target)
        continue;
      if (ds->columns[c].feature_index == j) {
        strcpy(feat_name, ds->columns[c].name);
        found = 1;
        break;
      }
      // Furnishing kontrolü
      if (strcmp(ds->dataset_name, "Housing") == 0 &&
          strcmp(ds->columns[c].name, "furnishingstatus") == 0) {
        if (ds->columns[c].feature_index == j) {
          strcpy(feat_name, "furn_furnished");
          found = 1;
          break;
        }
        if (ds->columns[c].feature_index + 1 == j) {
          strcpy(feat_name, "furn_semifurnished");
          found = 1;
          break;
        }
        if (ds->columns[c].feature_index + 2 == j) {
          strcpy(feat_name, "furn_unfurnished");
          found = 1;
          break;
        }
      }
    }
    if (!found)
      sprintf(feat_name, "feat_%d", j);
    else {
      // Normalizasyon eki ekle
      if (strstr(feat_name, "furn_") == NULL &&
          strcmp(feat_name, "mainroad") != 0 &&
          strcmp(feat_name, "guestroom") != 0 &&
          strcmp(feat_name, "basement") != 0) {
        strcat(feat_name, "_norm");
      }
    }
  }

  pthread_mutex_lock(&print_mutex);
  fprintf(args->out, "[beta-Thread %d] Calculating beta%d (%s)...\n",
          args->thread_id, j + 1, feat_name);
  pthread_mutex_unlock(&print_mutex);

  // XtX hesaplama (j. satır)
  for (int k = 0; k < args->n_features; k++) {
    double sum = 0.0;
    for (int i = 0; i < args->n_samples; i++) {
      sum += ds->X[i][j] * ds->X[i][k];
    }
    args->XtX[j][k] = sum;
  }
  // Xty hesaplama (j. eleman)
  double sum_y = 0.0;
  for (int i = 0; i < args->n_samples; i++) {
    sum_y += ds->X[i][j] * ds->y[i];
  }
  args->Xty[j] = sum_y;
  return NULL;
}

// Normal denklemleri çözmek için Gaussian Elimination yöntemi
void solve_linear_system(double **A, double *b, double *x, int n) {
  // İleri Eleme (Forward Elimination)
  for (int k = 0; k < n; k++) {
    int pivot = k;
    double max_val = fabs(A[k][k]);
    for (int i = k + 1; i < n; i++) {
      if (fabs(A[i][k]) > max_val) {
        max_val = fabs(A[i][k]);
        pivot = i;
      }
    }
    double *tempPtr = A[k];
    A[k] = A[pivot];
    A[pivot] = tempPtr;
    double tempVal = b[k];
    b[k] = b[pivot];
    b[pivot] = tempVal;

    if (fabs(A[k][k]) < 1e-9)
      continue;

    for (int i = k + 1; i < n; i++) {
      double factor = A[i][k] / A[k][k];
      for (int j = k; j < n; j++)
        A[i][j] -= factor * A[k][j];
      b[i] -= factor * b[k];
    }
  }
  // Geri Yerine Koyma (Back Substitution)
  for (int i = n - 1; i >= 0; i--) {
    double sum = b[i];
    for (int j = i + 1; j < n; j++)
      sum -= A[i][j] * x[j];
    if (fabs(A[i][i]) > 1e-9)
      x[i] = sum / A[i][i];
    else
      x[i] = 0;
  }
}

// DEVAM (Önceki dosyanın devamı - train_dataset fonksiyonunun tamamı)

void train_dataset(Dataset *ds, FILE *out) {
  fprintf(out, "Spawning coefficient calculation threads...\n");
  int nf = ds->num_features;
  int ns = ds->num_samples;

  double **XtX = malloc(nf * sizeof(double *));
  for (int i = 0; i < nf; i++)
    XtX[i] = calloc(nf, sizeof(double));
  double *Xty = calloc(nf, sizeof(double));

  pthread_t threads[COEFF_THREAD_LIMIT];
  CoeffThreadArgs args[COEFF_THREAD_LIMIT];

  for (int j = 1; j < nf; j++) {
    args[j].ds = ds;
    args[j].j = j;
    args[j].n_samples = ns;
    args[j].n_features = nf;
    args[j].XtX = XtX;
    args[j].Xty = Xty;
    args[j].out = out;
    args[j].thread_id = j;
    pthread_create(&threads[j], NULL, coeff_worker, &args[j]);
  }

  // Bias hesaplama
  args[0].ds = ds;
  args[0].j = 0;
  args[0].n_samples = ns;
  args[0].n_features = nf;
  args[0].XtX = XtX;
  args[0].Xty = Xty;
  for (int k = 0; k < nf; k++) {
    double sum = 0;
    for (int i = 0; i < ns; i++)
      sum += ds->X[i][0] * ds->X[i][k];
    XtX[0][k] = sum;
  }
  double sum_y = 0;
  for (int i = 0; i < ns; i++)
    sum_y += ds->X[i][0] * ds->y[i];
  Xty[0] = sum_y;

  for (int j = 1; j < nf; j++)
    pthread_join(threads[j], NULL);

  fprintf(out, "All coefficient threads joined.\n");
  fprintf(out, "Solving (X^TX)beta = X^Ty ...\n");

  ds->coefficients = malloc(nf * sizeof(double));
  solve_linear_system(XtX, Xty, ds->coefficients, nf);

  for (int i = 0; i < nf; i++)
    free(XtX[i]);
  free(XtX);
  free(Xty);

  fprintf(out, "Training completed.\n");
  fprintf(out, "FINAL MODEL (Normalized Form)\n");
  ColumnInfo *target = &ds->columns[ds->target_index];
  fprintf(out, "%s_norm =\n", target->name);
  fprintf(out, "%.4f\n", ds->coefficients[0]);

  for (int f = 1; f < nf; f++) {
    char fname[50];
    int found = 0;
    for (int c = 0; c < ds->total_columns; c++) {
      if (ds->columns[c].is_target)
        continue;
      if (ds->columns[c].feature_index == f) {
        strcpy(fname, ds->columns[c].name);
        found = 1;
        break;
      }
      if (strcmp(ds->dataset_name, "Housing") == 0 &&
          strcmp(ds->columns[c].name, "furnishingstatus") == 0) {
        if (ds->columns[c].feature_index == f) {
          strcpy(fname, "furn_furnished");
          found = 1;
          break;
        }
        if (ds->columns[c].feature_index + 1 == f) {
          strcpy(fname, "furn_semifurnished");
          found = 1;
          break;
        }
        if (ds->columns[c].feature_index + 2 == f) {
          strcpy(fname, "furn_unfurnished");
          found = 1;
          break;
        }
      }
    }
    if (found) {
      if (strstr(fname, "furn_") == NULL && strcmp(fname, "mainroad") != 0 &&
          strcmp(fname, "guestroom") != 0 && strcmp(fname, "basement") != 0) {
        strcat(fname, "_norm");
      }
      fprintf(out, "+ %.4f * %s\n", ds->coefficients[f], fname);
    }
  }
}

void perform_prediction_session(Dataset *ds, FILE *in_stream,
                                FILE *out_stream) {
  while (1) {
    fprintf(out_stream, "Enter new instance for prediction:\n");
    fflush(out_stream);

    double *x_norm = (double *)calloc(ds->num_features, sizeof(double));
    x_norm[0] = 1.0;

    char input[STRING_BUFFER_LIMIT];
    char display_log[4096] = "";

    for (int i = 0; i < ds->total_columns; i++) {
      ColumnInfo *col = &ds->columns[i];
      if (col->is_target)
        continue;

      int is_furn = (strcmp(ds->dataset_name, "Housing") == 0 &&
                     strcmp(col->name, "furnishingstatus") == 0);
      int f = col->feature_index;
      if (f < 0)
        continue;

      while (1) {
        fprintf(out_stream, "%s", col->name);
        if (col->is_numeric)
          fprintf(out_stream, " (xmin=%.0f xmax=%.0f):\n", col->min_val,
                  col->max_val);
        else if (is_furn)
          fprintf(out_stream, " (furnished, semi-furnished, unfurnished):\n");
        else
          fprintf(out_stream, " (yes/no):\n");
        fflush(out_stream);

        if (!fgets(input, sizeof(input), in_stream))
          return;
        trim_inplace(input);
        if (strlen(input) == 0)
          continue;

        if (col->is_numeric) {
          double val_raw;
          if (!try_parse_double(input, &val_raw)) {
            fprintf(out_stream, "Invalid number. Try again.\n");
            continue;
          }
          double val_norm = 0.0;
          if (col->max_val > col->min_val)
            val_norm = (val_raw - col->min_val) / (col->max_val - col->min_val);
          x_norm[f] = val_norm;
          char tmp[100];
          sprintf(tmp, "%s_norm = %.4f\n", col->name, val_norm);
          strcat(display_log, tmp);
          break;
        } else {
          to_lowercase(input);
          if (is_furn) {
            x_norm[f] = x_norm[f + 1] = x_norm[f + 2] = 0.0;
            if (strcmp(input, "furnished") == 0)
              x_norm[f] = 1.0;
            else if (strcmp(input, "semi-furnished") == 0)
              x_norm[f + 1] = 1.0;
            else if (strcmp(input, "unfurnished") == 0)
              x_norm[f + 2] = 1.0;
            else {
              fprintf(out_stream, "Invalid input. Use furnished / "
                                  "semi-furnished / unfurnished.\n");
              continue;
            }
            char result[100]; // Boyutu yeterince büyük tutun
            // 1. Formatla:
            snprintf(result, sizeof(result),
                     "furnished:%d semi-furnished:%d unfurnished:%d\n",
                     (int)x_norm[f], (int)x_norm[f + 1], (int)x_norm[f + 2]);

            // 2. Ana log değişkenine ekle:
            strcat(display_log, result);
            break;
          } else {
            if (strcmp(input, "yes") == 0 || strcmp(input, "y") == 0) {
              x_norm[f] = 1.0;
            } else if (strcmp(input, "no") == 0 || strcmp(input, "n") == 0) {
              x_norm[f] = 0.0;
            } else {
              fprintf(out_stream, "Invalid (yes/no).\n");
              continue;
            }
            char tmp[100];
            sprintf(tmp, "%s = %.0f\n", col->name, x_norm[f]);
            strcat(display_log, tmp);
            break;
          }
        }
      }
    }

    fprintf(out_stream, "Normalizing new input...\n");

    int t_ctr = 1;
    for (int i = 0; i < ds->total_columns; i++) {
      if (ds->columns[i].is_numeric || ds->columns[i].is_target) {
        fprintf(out_stream, "[Thread N%d] Normalizing %s...\n", t_ctr++,
                ds->columns[i].name);
      }
    }

    fprintf(out_stream, "%s", display_log);

    double y_hat_norm = 0.0;
    for (int j = 0; j < ds->num_features; j++)
      y_hat_norm += ds->coefficients[j] * x_norm[j];

    ColumnInfo *target = &ds->columns[ds->target_index];
    fprintf(out_stream, "Predicted normalized %s: %.5f\n", target->name,
            y_hat_norm);

    fprintf(out_stream, "Reverse-normalizing target...\n");
    fprintf(out_stream, "%s = %.5f * (%.0f - %.0f) + %.0f\n", target->name,
            y_hat_norm, target->max_val, target->min_val, target->min_val);

    double y_real =
        y_hat_norm * (target->max_val - target->min_val) + target->min_val;
    char formatted_price[50];
    format_comma(y_real, formatted_price);
    fprintf(out_stream, "%s ~ %s\n", target->name, formatted_price);

    fprintf(out_stream, "PRICE PREDICTION RESULTS:\n");
    fprintf(out_stream, "Normalized prediction : %.5f\n", y_hat_norm);
    fprintf(out_stream, "Real-scale prediction : %s TL\n", formatted_price);

    free(x_norm);

    fprintf(out_stream, "Do you want to continue? (Y/n):\n");
    fflush(out_stream);
    if (!fgets(input, sizeof(input), in_stream))
      break;
    trim_inplace(input);
    if (strcmp(input, "n") == 0 || strcmp(input, "N") == 0)
      break;
  }
}

// HER İSTEMCİYİ AYRI THREAD'DE İŞLE
void *handle_client(void *arg) {
  ClientThreadArgs *client_args = (ClientThreadArgs *)arg;
  int socket_fd = client_args->socket_fd;
  int client_id = client_args->client_id;

  printf("[Server] Client %d connected (Thread ID: %lu)\n", client_id,
         pthread_self());

  // Socket'i FILE* stream'e çevir
  FILE *cin = fdopen(dup(socket_fd), "r");
  FILE *cout = fdopen(dup(socket_fd), "w");

  if (!cin || !cout) {
    printf("[Server] Failed to create streams for client %d\n", client_id);
    close(socket_fd);
    free(client_args);
    return NULL;
  }

  // Karşılama mesajı
  fprintf(cout, "WELCOME TO PRICE PREDICTION SERVER\n");
  fprintf(cout, "Available Datasets:\n");
  fprintf(cout, " - %s[1]\n", HOUS_CSV);
  fprintf(cout, " - %s[2]\n", STUD_CSV);
  fprintf(cout, " - %s[3]\n", MULT_CSV);
  fprintf(cout, "Enter CSV file name to load:\n");
  fflush(cout);

  char buffer[100];
  if (fgets(buffer, sizeof(buffer), cin)) {
    trim_inplace(buffer);
    Dataset ds = {0};
    int valid = 0;
    char filepath[100];
    char internal_name[100];

    if (strcmp(buffer, "1") == 0) {
      strcpy(filepath, HOUS_CSV);
      strcpy(internal_name, "Housing");
      valid = 1;
    } else if (strcmp(buffer, "2") == 0) {
      strcpy(filepath, STUD_CSV);
      strcpy(internal_name, "Student_Performance");
      valid = 1;
    } else if (strcmp(buffer, "3") == 0) {
      strcpy(filepath, MULT_CSV);
      strcpy(internal_name, "Multiple");
      valid = 1;
    }

    if (valid) {
      load_dataset_structure(&ds, internal_name, filepath, cout);
      encode_categorical_columns_with_threads(&ds, cout);
      normalize_numeric_columns_with_threads(&ds, cout);
      train_dataset(&ds, cout);
      perform_prediction_session(&ds, cin, cout);
      fprintf(cout, "Thank you for using PRICE PREDICTION SERVER! Good Bye!\n");
    } else {
      fprintf(cout, "Error: Dataset not found or invalid name.\n");
    }
  }

  fclose(cin);
  fclose(cout);
  close(socket_fd);

  printf("[Server] Client %d disconnected\n", client_id);
  free(client_args);
  return NULL;
}

// SUNUCU ANA FONKSİYONU - ÇOKLU İSTEMCİ DESTEĞİ
void start_server() {
  int server_fd, new_socket;
  struct sockaddr_in address;
  int opt = 1;
  int addrlen = sizeof(address);
  int client_counter = 0;

  if ((server_fd = socket(AF_INET, SOCK_STREAM, 0)) == 0) {
    perror("socket failed");
    exit(1);
  }

  if (setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt))) {
    perror("setsockopt");
    exit(1);
  }

  address.sin_family = AF_INET;
  address.sin_addr.s_addr = INADDR_ANY;
  address.sin_port = htons(PORT_NUMBER);

  if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
    perror("bind failed");
    exit(1);
  }

  if (listen(server_fd, 10) < 0) { // Backlog 10'a çıkarıldı
    perror("listen");
    exit(1);
  }

  printf("===========================================\n");
  printf("Server listening on port %d...\n", PORT_NUMBER);
  printf("Multi-client mode ENABLED\n");
  printf("Ready to accept multiple telnet connections\n");
  printf("===========================================\n");

  while (1) {
    printf("\n[Server] Waiting for new connection...\n");

    if ((new_socket = accept(server_fd, (struct sockaddr *)&address,
                             (socklen_t *)&addrlen)) < 0) {
      perror("accept");
      continue;
    }

    // Yeni istemci için argüman hazırla
    ClientThreadArgs *client_args = malloc(sizeof(ClientThreadArgs));
    client_args->socket_fd = new_socket;
    client_args->client_id = ++client_counter;

    // Yeni thread oluştur
    pthread_t client_thread;
    if (pthread_create(&client_thread, NULL, handle_client, client_args) != 0) {
      perror("pthread_create failed");
      close(new_socket);
      free(client_args);
      continue;
    }

    // Thread'i detach et (otomatik temizlik)
    pthread_detach(client_thread);

    printf("[Server] Client %d assigned to thread %lu\n", client_counter,
           client_thread);
  }

  close(server_fd);
}
